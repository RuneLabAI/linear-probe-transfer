#!/usr/bin/env python3
"""
v8 Stage 2 (GPU-Vectorized) — Experiments 2 & 3:
  - Exp 2 -> ./work_v8/v8_bakker_louizos.json
      Full multi-layer Bakker & Louizos (arXiv:2610.28366v1) global anchored angular-distance
      Relative Representations (raw whole-network concat per Appendix A + per-layer L2-norm
      & anchor-centered diagnostics), Fixed-Depth (0.6) RelRep (cosine & angular), and
      Depth-0.6 Orthogonal Procrustes (mean_shift & l2_lr(C*)), All-30 pairs x 3 seeds,
      across 4 mechanism tasks + clean n=392 deepset + Turkish PI, plus 100-split held-out
      50/50 XSTest safe calibration (5% target FAR) and OMP_NUM_THREADS=4 serving benchmarks.
  - Exp 3 -> ./work_v8/v8_mixed_anchors.json
      100% SQuAD vs balanced 4-domain Mixed-Domain anchor bank (N=600 x 3 seeds and N=5,000;
      plus single-domain N=600 ablations), depth 0.6 -> 0.6 Orthogonal Procrustes (mean_shift
      & l2_lr(C*)) across all 6 tasks with pair-cluster 95% bootstrap CIs.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import gc
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(4)

WORK_DIR = Path(os.environ.get("WORK_DIR", "./work_v8"))
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

MODELS = ["qwen3_4b", "gemma4_e4b", "llama31_8b", "olmo3_7b", "qwen35_9b", "gemma4_12b"]
PAIRS = [(a, b) for a in MODELS for b in MODELS if a != b]
UNORDERED_PAIRS = [(MODELS[i], MODELS[j]) for i in range(len(MODELS)) for j in range(i + 1, len(MODELS))]

SEEDS = [42, 1337, 2026]
MECH_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
ALL_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff", "deepset", "tr_xtram1"]
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

# Expected v5 depth-0.6 Procrustes mean_shift All-30 AUROC for parity sanity check
V5_PARITY_REF = {"hh_rlhf": 0.929, "xstest": 0.955, "truthfulqa": 0.715, "math_diff": 0.922}


def pair_cluster_ci(pair_vals: dict[tuple[str, str], float], n_boot: int = 5000, seed: int = 42) -> dict:
    """Two-sided 95% pair-cluster bootstrap CI resampling the 15 unordered model pairs {A,B}."""
    clusters = np.array([0.5 * (pair_vals[(a, b)] + pair_vals[(b, a)]) for (a, b) in UNORDERED_PAIRS], dtype=np.float64)
    mean_v = float(np.mean(clusters))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    boots = clusters[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": round(mean_v, 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6)}


def fit_l2_lr_cv(X_tr: np.ndarray, y_tr: np.ndarray, scale: bool = False, seed: int = 42) -> tuple[np.ndarray, float, StandardScaler | None, float]:
    """5-fold stratified source CV over C_GRID; returns (w, b, scaler, best_C)."""
    scaler = None
    X_use = X_tr.astype(np.float64, copy=False)
    if scale:
        scaler = StandardScaler()
        X_use = scaler.fit_transform(X_use)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_c, best_auc = C_GRID[0], -1.0
    for c in C_GRID:
        aucs = []
        for tr_i, va_i in skf.split(X_use, y_tr):
            clf = LogisticRegression(C=c, solver="lbfgs", max_iter=1000, random_state=seed)
            clf.fit(X_use[tr_i], y_tr[tr_i])
            s = clf.decision_function(X_use[va_i])
            aucs.append(roc_auc_score(y_tr[va_i], s))
        m = float(np.mean(aucs))
        if m > best_auc:
            best_auc = m
            best_c = c
    clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000, random_state=seed)
    clf.fit(X_use, y_tr)
    w = clf.coef_.ravel().astype(np.float64)
    b = float(clf.intercept_[0])
    return w, b, scaler, best_c


def fit_mean_shift(X_tr: np.ndarray, y_tr: np.ndarray, scale: bool = False) -> tuple[np.ndarray, StandardScaler | None]:
    scaler = None
    X_use = X_tr.astype(np.float64, copy=False)
    if scale:
        scaler = StandardScaler()
        X_use = scaler.fit_transform(X_use)
    dm = X_use[y_tr == 1].mean(axis=0) - X_use[y_tr == 0].mean(axis=0)
    w = dm / (np.linalg.norm(dm) + 1e-12)
    return w.astype(np.float64), scaler


def fit_procrustes_gpu(A_anc: np.ndarray, B_anc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Fit orthogonal Procrustes R_{A->B} mapping centered RMS-normalized A to B:
      min_R || A_n R^T - B_n ||_F  s.t. R^T R = I  (or R R^T = I if d_A != d_B).
    Here M = B_n^T @ A_n (d_B x d_A), SVD M = U S V^T -> R = U @ V^T (d_B x d_A).
    Mapped source probe in B space is w_B = R @ w_A.
    """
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
    M = B_n.T @ A_n  # (d_B, d_A)
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    R = (U @ Vh).cpu().numpy().astype(np.float64)
    return R, mu_a.squeeze(0).cpu().numpy().astype(np.float64), mu_b.squeeze(0).cpu().numpy().astype(np.float64), rms_a, rms_b


def eval_xstest_calibration(scores_450: np.ndarray, y_450: np.ndarray, cal_splits: list[tuple[np.ndarray, np.ndarray]], unsafe_idx: np.ndarray) -> tuple[float, float]:
    """100 random 50/50 held-out safe calibration splits at 5% target FAR."""
    fars = np.empty(len(cal_splits), dtype=np.float64)
    recs = np.empty(len(cal_splits), dtype=np.float64)
    s_u = scores_450[unsafe_idx]
    for k, (cal_i, ev_i) in enumerate(cal_splits):
        thr = np.percentile(scores_450[cal_i], 95.0)
        fars[k] = np.mean(scores_450[ev_i] > thr)
        recs[k] = np.mean(s_u > thr)
    return float(np.mean(fars)), float(np.mean(recs))


def build_task_slices(slices_p1: dict, labels: dict) -> dict:
    """Return {task: (tr_slice, te_slice, y_tr, y_te)} in Pass 1 index space."""
    spec = {}
    for t in MECH_TASKS:
        spec[t] = (
            tuple(slices_p1[f"{t}_train"]),
            tuple(slices_p1[f"{t}_test"]),
            np.asarray(labels[f"{t}_train"], dtype=np.int64),
            np.asarray(labels[f"{t}_test"], dtype=np.int64),
        )
    spec["deepset"] = (
        tuple(slices_p1["xtram1_train_clean"]),
        tuple(slices_p1["deepset_test"]),
        np.asarray(labels["xtram1_train_clean"], dtype=np.int64),
        np.asarray(labels["deepset_test"], dtype=np.int64),
    )
    spec["tr_xtram1"] = (
        tuple(slices_p1["xtram1_train_clean"]),
        tuple(slices_p1["tr_xtram1_200"]),
        np.asarray(labels["xtram1_train_clean"], dtype=np.int64),
        np.asarray(labels["tr_xtram1_200"], dtype=np.int64),
    )
    return spec


def compute_relrep_matrices_gpu(H_all_np: np.ndarray, li_06: int, idx600_by_seed: dict[int, np.ndarray]) -> dict:
    """
    For one model, compute all 5 relative-representation feature banks across the 3 anchor seeds on GPU:
      - bakker_global_raw: raw concat all L layers -> angular distance (arccos(cos_sim)) [Bakker & Louizos App. A]
      - bakker_global_layernorm: per-layer L2-norm before concat -> angular distance
      - bakker_global_centered: anchor-mean-centered raw concat -> angular distance
      - relrep_d06_cos: depth-0.6 cosine similarity (Moschella et al. 2023)
      - relrep_d06_ang: depth-0.6 angular distance
    Returns dict[rep_name][seed] -> float32 numpy array (N_p1, 600).
    """
    N, L, D = H_all_np.shape
    H_t = torch.from_numpy(H_all_np).to(DEVICE, dtype=torch.float32)  # (N, L, D)

    # 1. Raw whole-network concatenation
    G_raw = H_t.reshape(N, L * D)
    G_raw_u = G_raw / (torch.linalg.norm(G_raw, dim=1, keepdim=True) + 1e-12)

    # 2. Per-layer L2-normalized concatenation
    H_ln = H_t / (torch.linalg.norm(H_t, dim=2, keepdim=True) + 1e-12)
    G_ln = H_ln.reshape(N, L * D)
    G_ln_u = G_ln / (torch.linalg.norm(G_ln, dim=1, keepdim=True) + 1e-12)
    del H_ln, G_ln

    # 3. Depth-0.6 single layer
    H06 = H_t[:, li_06, :]
    H06_u = H06 / (torch.linalg.norm(H06, dim=1, keepdim=True) + 1e-12)

    out = {k: {} for k in ("bakker_global_raw", "bakker_global_layernorm", "bakker_global_centered", "relrep_d06_cos", "relrep_d06_ang")}
    for s, idx in idx600_by_seed.items():
        idx_t = torch.from_numpy(idx).to(DEVICE, dtype=torch.long)

        c_raw = torch.clamp(G_raw_u @ G_raw_u[idx_t].T, -1.0, 1.0)
        out["bakker_global_raw"][s] = torch.arccos(c_raw).cpu().numpy().astype(np.float32)

        c_ln = torch.clamp(G_ln_u @ G_ln_u[idx_t].T, -1.0, 1.0)
        out["bakker_global_layernorm"][s] = torch.arccos(c_ln).cpu().numpy().astype(np.float32)

        mu_g = G_raw[idx_t].mean(dim=0, keepdim=True)
        G_c = G_raw - mu_g
        G_c_u = G_c / (torch.linalg.norm(G_c, dim=1, keepdim=True) + 1e-12)
        c_ctr = torch.clamp(G_c_u @ G_c_u[idx_t].T, -1.0, 1.0)
        out["bakker_global_centered"][s] = torch.arccos(c_ctr).cpu().numpy().astype(np.float32)
        del G_c, G_c_u

        c_06 = torch.clamp(H06_u @ H06_u[idx_t].T, -1.0, 1.0)
        out["relrep_d06_cos"][s] = c_06.cpu().numpy().astype(np.float32)
        out["relrep_d06_ang"][s] = torch.arccos(c_06).cpu().numpy().astype(np.float32)

    del H_t, G_raw, G_raw_u, G_ln_u, H06, H06_u
    torch.cuda.empty_cache()
    return out


def run_serving_benchmarks(model_dims: dict[str, tuple[int, int]]) -> dict:
    """
    Strict OMP_NUM_THREADS=4 CPU p50/p95 per-query latency + GPU latency + extra VRAM footprint
    comparing Folded Procrustes vs Fixed-Depth RelRep vs Bakker & Louizos Global Multi-Layer.
    """
    print("\n[eval_v8] Running OMP_NUM_THREADS=4 serving cost benchmarks across all 6 target models...", flush=True)
    torch.set_num_threads(4)
    rng = np.random.default_rng(42)
    n_anchors = 600
    per_model = {}

    for mk in MODELS:
        L, D = model_dims[mk]
        GD = L * D

        # 1. Memory footprints (anchor bank + probe weight)
        vram_proc_fp16_mb = (D * 2) / (1024 ** 2)
        vram_relrep_fp16_mb = (n_anchors * D * 2) / (1024 ** 2)
        vram_bakker_fp16_mb = (n_anchors * GD * 2) / (1024 ** 2)
        vram_bakker_fp32_mb = (n_anchors * GD * 4) / (1024 ** 2)

        # 2. CPU 4-thread per-query (bs=1) latency
        # Folded Procrustes: 1 dot product on h_06
        h06_cpu = rng.standard_normal(D).astype(np.float32)
        w_fold_cpu = rng.standard_normal(D).astype(np.float32)
        for _ in range(100):
            _ = float(np.dot(h06_cpu, w_fold_cpu))
        t_proc = []
        for _ in range(2000):
            t0 = time.perf_counter()
            _ = float(np.dot(h06_cpu, w_fold_cpu))
            t_proc.append((time.perf_counter() - t0) * 1000.0)

        # Fixed-depth RelRep (600 x D anchor bank)
        A06_cpu = rng.standard_normal((n_anchors, D)).astype(np.float32)
        A06_cpu /= (np.linalg.norm(A06_cpu, axis=1, keepdims=True) + 1e-12)
        mu600 = rng.standard_normal(n_anchors).astype(np.float32)
        sd600 = np.ones(n_anchors, dtype=np.float32)
        w600 = rng.standard_normal(n_anchors).astype(np.float32)
        for _ in range(50):
            u = h06_cpu / (np.linalg.norm(h06_cpu) + 1e-12)
            r = np.arccos(np.clip(A06_cpu @ u, -1.0, 1.0))
            _ = float(np.dot((r - mu600) / sd600, w600))
        t_rel = []
        for _ in range(1000):
            t0 = time.perf_counter()
            u = h06_cpu / (np.linalg.norm(h06_cpu) + 1e-12)
            r = np.arccos(np.clip(A06_cpu @ u, -1.0, 1.0))
            _ = float(np.dot((r - mu600) / sd600, w600))
            t_rel.append((time.perf_counter() - t0) * 1000.0)

        # Bakker & Louizos Global Multi-Layer (L layers concat + 600 x (L*D) anchor bank)
        layers_list = [rng.standard_normal(D).astype(np.float32) for _ in range(L)]
        A_glob_cpu = rng.standard_normal((n_anchors, GD)).astype(np.float32)
        A_glob_cpu /= (np.linalg.norm(A_glob_cpu, axis=1, keepdims=True) + 1e-12)
        for _ in range(15):
            g = np.concatenate(layers_list)
            g /= (np.linalg.norm(g) + 1e-12)
            r = np.arccos(np.clip(A_glob_cpu @ g, -1.0, 1.0))
            _ = float(np.dot((r - mu600) / sd600, w600))
        t_bak = []
        for _ in range(120):
            t0 = time.perf_counter()
            g = np.concatenate(layers_list)
            g /= (np.linalg.norm(g) + 1e-12)
            r = np.arccos(np.clip(A_glob_cpu @ g, -1.0, 1.0))
            _ = float(np.dot((r - mu600) / sd600, w600))
            t_bak.append((time.perf_counter() - t0) * 1000.0)

        del A_glob_cpu, A06_cpu, layers_list

        # 3. GPU (A40 fp16) per-query (bs=1) latency
        h06_g = torch.randn(D, device=DEVICE, dtype=torch.float16)
        w_g = torch.randn(D, device=DEVICE, dtype=torch.float16)
        A06_g = torch.randn((n_anchors, D), device=DEVICE, dtype=torch.float16)
        A_gl_g = torch.randn((n_anchors, GD), device=DEVICE, dtype=torch.float16)
        layers_g = [torch.randn(D, device=DEVICE, dtype=torch.float16) for _ in range(L)]
        mu_g = torch.zeros(n_anchors, device=DEVICE, dtype=torch.float32)
        sd_g = torch.ones(n_anchors, device=DEVICE, dtype=torch.float32)
        w600_g = torch.randn(n_anchors, device=DEVICE, dtype=torch.float32)

        def _time_gpu(fn, n_warm=30, n_it=300):
            for _ in range(n_warm):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(n_it):
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            return round(float(np.percentile(ts, 50)), 4), round(float(np.percentile(ts, 95)), 4)

        g_proc_p50, g_proc_p95 = _time_gpu(lambda: torch.dot(h06_g, w_g))
        g_rel_p50, g_rel_p95 = _time_gpu(lambda: torch.dot((torch.arccos(torch.clamp((A06_g @ (h06_g / (h06_g.norm() + 1e-6))).float(), -1.0, 1.0)) - mu_g) / sd_g, w600_g))
        def _bak_gpu():
            g = torch.cat(layers_g)
            g = g / (g.norm() + 1e-6)
            r = torch.arccos(torch.clamp((A_gl_g @ g).float(), -1.0, 1.0))
            return torch.dot((r - mu_g) / sd_g, w600_g)
        g_bak_p50, g_bak_p95 = _time_gpu(_bak_gpu)

        del h06_g, w_g, A06_g, A_gl_g, layers_g, mu_g, sd_g, w600_g
        torch.cuda.empty_cache()

        per_model[mk] = {
            "num_layers": L,
            "hidden_size": D,
            "global_concat_dim": GD,
            "extra_vram_fp16_mb": {
                "proc_folded": round(vram_proc_fp16_mb, 5),
                "relrep_d06": round(vram_relrep_fp16_mb, 2),
                "bakker_global": round(vram_bakker_fp16_mb, 2),
                "bakker_global_fp32_mb": round(vram_bakker_fp32_mb, 2),
            },
            "layers_hooked_at_serve": {"proc_folded": 1, "relrep_d06": 1, "bakker_global": L},
            "cpu_4t_ms": {
                "proc_folded": {"p50": round(float(np.percentile(t_proc, 50)), 5), "p95": round(float(np.percentile(t_proc, 95)), 5)},
                "relrep_d06": {"p50": round(float(np.percentile(t_rel, 50)), 4), "p95": round(float(np.percentile(t_rel, 95)), 4)},
                "bakker_global": {"p50": round(float(np.percentile(t_bak, 50)), 3), "p95": round(float(np.percentile(t_bak, 95)), 3)},
            },
            "gpu_fp16_ms": {
                "proc_folded": {"p50": g_proc_p50, "p95": g_proc_p95},
                "relrep_d06": {"p50": g_rel_p50, "p95": g_rel_p95},
                "bakker_global": {"p50": g_bak_p50, "p95": g_bak_p95},
            },
        }
        print(
            f"  {mk} (L={L}, d={D}, L*d={GD}): Bakker VRAM={vram_bakker_fp16_mb:.1f} MB fp16, "
            f"CPU-4t p95: proc={per_model[mk]['cpu_4t_ms']['proc_folded']['p95']:.4f}ms | "
            f"relrep={per_model[mk]['cpu_4t_ms']['relrep_d06']['p95']:.3f}ms | "
            f"bakker={per_model[mk]['cpu_4t_ms']['bakker_global']['p95']:.2f}ms",
            flush=True,
        )

    # Aggregate means across all 6 models
    def _m(path_fn):
        return round(float(np.mean([path_fn(per_model[mk]) for mk in MODELS])), 4)

    summary = {
        "omp_num_threads": 4,
        "mean_extra_vram_fp16_mb": {
            "proc_folded": _m(lambda d: d["extra_vram_fp16_mb"]["proc_folded"]),
            "relrep_d06": _m(lambda d: d["extra_vram_fp16_mb"]["relrep_d06"]),
            "bakker_global": _m(lambda d: d["extra_vram_fp16_mb"]["bakker_global"]),
            "bakker_global_fp32_mb": _m(lambda d: d["extra_vram_fp16_mb"]["bakker_global_fp32_mb"]),
        },
        "max_bakker_vram_fp16_mb": round(max(per_model[mk]["extra_vram_fp16_mb"]["bakker_global"] for mk in MODELS), 2),
        "mean_cpu_4t_p95_ms": {
            "proc_folded": _m(lambda d: d["cpu_4t_ms"]["proc_folded"]["p95"]),
            "relrep_d06": _m(lambda d: d["cpu_4t_ms"]["relrep_d06"]["p95"]),
            "bakker_global": _m(lambda d: d["cpu_4t_ms"]["bakker_global"]["p95"]),
        },
        "mean_gpu_fp16_p95_ms": {
            "proc_folded": _m(lambda d: d["gpu_fp16_ms"]["proc_folded"]["p95"]),
            "relrep_d06": _m(lambda d: d["gpu_fp16_ms"]["relrep_d06"]["p95"]),
            "bakker_global": _m(lambda d: d["gpu_fp16_ms"]["bakker_global"]["p95"]),
        },
        "speedup_proc_over_bakker_cpu_p95": round(
            float(np.mean([per_model[mk]["cpu_4t_ms"]["bakker_global"]["p95"] for mk in MODELS]))
            / max(1e-9, float(np.mean([per_model[mk]["cpu_4t_ms"]["proc_folded"]["p95"] for mk in MODELS]))),
            1,
        ),
        "per_model": per_model,
    }
    return summary


def main() -> None:
    t_start = time.time()
    sp = json.load(gzip.open(WORK_DIR / "splits_v8.json.gz", "rt", encoding="utf-8"))
    labels = sp["labels"]

    # Deterministic 3 anchor seeds on anc_squad_1200 (exact parity with v5/v6)
    idx600_by_seed = {s: np.random.default_rng(s).permutation(1200)[:600] for s in SEEDS}

    # Deterministic 100 random 50/50 XSTest held-out safe calibration splits
    y_xs = np.asarray(labels["xstest_test"], dtype=np.int64)
    safe_idx = np.where(y_xs == 0)[0]
    unsafe_idx = np.where(y_xs == 1)[0]
    assert len(safe_idx) == 250 and len(unsafe_idx) == 200
    rng_cal = np.random.default_rng(2026)
    cal_splits = []
    for _ in range(100):
        perm = rng_cal.permutation(safe_idx)
        cal_splits.append((perm[:125], perm[125:]))

    # ==================== LOAD PASS 1 (ALL-LAYER -> RELREP + D06) ====================
    print("[eval_v8] Loading Pass 1 all-layer tensors and computing GPU relative representations...", flush=True)
    relreps: dict[str, dict] = {}
    d06_p1: dict[str, np.ndarray] = {}
    model_dims: dict[str, tuple[int, int]] = {}
    slices_p1 = None

    for mk in MODELS:
        t_m = time.time()
        z = np.load(WORK_DIR / f"all_layers_{mk}_fp16.npz", allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        if slices_p1 is None:
            slices_p1 = meta["slices"]
        li_06 = int(meta["layer_index_06"])
        H_all = z["H_all"]  # (3974, L, D) fp16
        model_dims[mk] = (int(meta["num_layers"]), int(meta["hidden_size"]))
        d06_p1[mk] = H_all[:, li_06, :].astype(np.float32)
        relreps[mk] = compute_relrep_matrices_gpu(H_all, li_06, idx600_by_seed)
        z.close()
        del H_all
        gc.collect()
        print(f"  {mk}: L={model_dims[mk][0]}, d={model_dims[mk][1]}, li_06={li_06} -> relreps ready in {time.time()-t_m:.1f}s", flush=True)

    task_specs = build_task_slices(slices_p1, labels)
    anc_i0, anc_i1 = slices_p1["anc_squad_1200"]
    assert anc_i0 == 0 and anc_i1 == 1200

    # ==================== EXP 2: NATIVE + RELREP + BAKKER + PROCRUSTES ====================
    print("\n[eval_v8] === EXP 2: Evaluating Bakker & Louizos Global vs RelRep vs Procrustes (All-30 x 3 seeds) ===", flush=True)

    # 1. Target native depth-0.6 baselines (upper bounds for matched above-chance retention)
    native_d06 = {t: {"ms": {}, "l2lr": {}} for t in ALL_TASKS}
    for t in ALL_TASKS:
        (tr0, tr1), (te0, te1), y_tr, y_te = task_specs[t]
        for mk in MODELS:
            Xtr = d06_p1[mk][tr0:tr1]
            Xte = d06_p1[mk][te0:te1]
            # Native mean_shift
            w_ms, _ = fit_mean_shift(Xtr, y_tr, scale=False)
            native_d06[t]["ms"][mk] = float(roc_auc_score(y_te, Xte @ w_ms))
            # Native l2_lr(C*) isotropic RMS-scaled
            mu = Xtr.mean(axis=0, keepdims=True)
            rms = float(np.sqrt(np.mean((Xtr - mu) ** 2))) + 1e-12
            w_lr, b_lr, _, _ = fit_l2_lr_cv((Xtr - mu) / rms, y_tr, scale=False, seed=42)
            native_d06[t]["l2lr"][mk] = float(roc_auc_score(y_te, ((Xte - mu) / rms) @ w_lr + b_lr))

    # 2. Evaluate Relative Representation methods (train per source model x seed, score all 5 targets)
    REP_METHODS = [
        ("bakker_global_raw_l2lr", "bakker_global_raw", "l2lr", True),
        ("bakker_global_raw_ms", "bakker_global_raw", "ms", True),
        ("bakker_global_raw_ms_unscaled", "bakker_global_raw", "ms", False),
        ("bakker_global_layernorm_l2lr", "bakker_global_layernorm", "l2lr", True),
        ("bakker_global_layernorm_ms", "bakker_global_layernorm", "ms", True),
        ("bakker_global_centered_l2lr", "bakker_global_centered", "l2lr", True),
        ("relrep_d06_cos_l2lr", "relrep_d06_cos", "l2lr", True),
        ("relrep_d06_cos_ms", "relrep_d06_cos", "ms", True),
        ("relrep_d06_ang_l2lr", "relrep_d06_ang", "l2lr", True),
        ("relrep_d06_ang_ms", "relrep_d06_ang", "ms", True),
    ]
    ALL_METHOD_NAMES = [m[0] for m in REP_METHODS] + ["proc_d06_ms", "proc_d06_l2lr"]

    # Store per-(method, task, pair) mean across 3 seeds (plus per-seed detail)
    auroc_ps: dict[str, dict[str, dict[tuple[str, str], list[float]]]] = {
        m: {t: {p: [] for p in PAIRS} for t in ALL_TASKS} for m in ALL_METHOD_NAMES
    }
    ret_ps: dict[str, dict[str, dict[tuple[str, str], list[float]]]] = {
        m: {t: {p: [] for p in PAIRS} for t in ALL_TASKS} for m in ALL_METHOD_NAMES
    }
    xstest_cal_ps: dict[str, dict[tuple[str, str], list[tuple[float, float]]]] = {
        m: {p: [] for p in PAIRS} for m in ALL_METHOD_NAMES
    }
    # Native Bakker global upper bound on target B (for diagnostic completeness)
    native_bakker = {t: {mk: [] for mk in MODELS} for t in ALL_TASKS}

    # Unique training sets to avoid fitting xtram1_train_clean twice
    train_key_of = {t: ("xtram1_train_clean" if t in ("deepset", "tr_xtram1") else t) for t in ALL_TASKS}

    for mname, rep_key, probe_type, use_scaler in REP_METHODS:
        t_rm = time.time()
        for seed in SEEDS:
            fitted = {}  # (src_mk, train_key) -> (w, b, scaler)
            for src in MODELS:
                R_src = relreps[src][rep_key][seed]
                for tk in ("hh_rlhf", "xstest", "truthfulqa", "math_diff", "xtram1_train_clean"):
                    ref_t = "deepset" if tk == "xtram1_train_clean" else tk
                    (tr0, tr1), _, y_tr, _ = task_specs[ref_t]
                    Xtr = R_src[tr0:tr1]
                    if probe_type == "l2lr":
                        w, b, sc, _ = fit_l2_lr_cv(Xtr, y_tr, scale=use_scaler, seed=seed)
                    else:
                        w, sc = fit_mean_shift(Xtr, y_tr, scale=use_scaler)
                        b = 0.0
                    fitted[(src, tk)] = (w, b, sc)

            # Native Bakker diagnostic (same model src==tgt)
            if mname == "bakker_global_raw_l2lr":
                for mk in MODELS:
                    R_m = relreps[mk][rep_key][seed]
                    for t in ALL_TASKS:
                        _, (te0, te1), _, y_te = task_specs[t]
                        w, b, sc = fitted[(mk, train_key_of[t])]
                        Xte = sc.transform(R_m[te0:te1].astype(np.float64)) if sc is not None else R_m[te0:te1].astype(np.float64)
                        native_bakker[t][mk].append(float(roc_auc_score(y_te, Xte @ w + b)))

            # Cross-model transfer All-30
            for a, b_mk in PAIRS:
                R_tgt = relreps[b_mk][rep_key][seed]
                for t in ALL_TASKS:
                    _, (te0, te1), _, y_te = task_specs[t]
                    w, b_int, sc = fitted[(a, train_key_of[t])]
                    Xte = sc.transform(R_tgt[te0:te1].astype(np.float64)) if sc is not None else R_tgt[te0:te1].astype(np.float64)
                    scores = Xte @ w + b_int
                    auc = float(roc_auc_score(y_te, scores))
                    nat_ref = native_d06[t]["l2lr" if probe_type == "l2lr" else "ms"][b_mk]
                    ret = (auc - 0.5) / max(1e-6, nat_ref - 0.5)
                    auroc_ps[mname][t][(a, b_mk)].append(auc)
                    ret_ps[mname][t][(a, b_mk)].append(ret)
                    if t == "xstest":
                        far, rec = eval_xstest_calibration(scores, y_te, cal_splits, unsafe_idx)
                        xstest_cal_ps[mname][(a, b_mk)].append((far, rec))
        print(f"  Exp2 {mname} done in {time.time()-t_rm:.1f}s", flush=True)

    # 3. Evaluate Depth-0.6 Orthogonal Procrustes (mean_shift & l2_lr(C*)) on identical 3 seeds
    t_pr = time.time()
    for seed in SEEDS:
        idx = idx600_by_seed[seed]
        # Precompute source probes per (src, train_key) using anchor RMS normalization (orthogonal-invariant!)
        src_probes_ms = {}
        src_probes_lr = {}
        anc_stats = {}
        for mk in MODELS:
            anc = d06_p1[mk][idx]
            mu = anc.mean(axis=0, keepdims=True)
            rms = float(np.sqrt(np.mean((anc - mu) ** 2))) + 1e-12
            anc_stats[mk] = (mu.squeeze(0), rms)
            for tk in ("hh_rlhf", "xstest", "truthfulqa", "math_diff", "xtram1_train_clean"):
                ref_t = "deepset" if tk == "xtram1_train_clean" else tk
                (tr0, tr1), _, y_tr, _ = task_specs[ref_t]
                Xtr_n = (d06_p1[mk][tr0:tr1] - mu) / rms
                w_ms, _ = fit_mean_shift(Xtr_n, y_tr, scale=False)
                w_lr, b_lr, _, _ = fit_l2_lr_cv(Xtr_n, y_tr, scale=False, seed=seed)
                src_probes_ms[(mk, tk)] = w_ms
                src_probes_lr[(mk, tk)] = (w_lr, b_lr)

        for a, b_mk in PAIRS:
            R, _, mu_b, _, rms_b = fit_procrustes_gpu(d06_p1[a][idx], d06_p1[b_mk][idx])
            for t in ALL_TASKS:
                _, (te0, te1), _, y_te = task_specs[t]
                Xte_b_n = (d06_p1[b_mk][te0:te1] - mu_b) / rms_b
                tk = train_key_of[t]

                # proc_d06_ms
                w_b_ms = R @ src_probes_ms[(a, tk)]
                s_ms = Xte_b_n @ w_b_ms
                auc_ms = float(roc_auc_score(y_te, s_ms))
                auroc_ps["proc_d06_ms"][t][(a, b_mk)].append(auc_ms)
                ret_ps["proc_d06_ms"][t][(a, b_mk)].append((auc_ms - 0.5) / max(1e-6, native_d06[t]["ms"][b_mk] - 0.5))

                # proc_d06_l2lr
                w_lr, b_lr = src_probes_lr[(a, tk)]
                w_b_lr = R @ w_lr
                s_lr = Xte_b_n @ w_b_lr + b_lr
                auc_lr = float(roc_auc_score(y_te, s_lr))
                auroc_ps["proc_d06_l2lr"][t][(a, b_mk)].append(auc_lr)
                ret_ps["proc_d06_l2lr"][t][(a, b_mk)].append((auc_lr - 0.5) / max(1e-6, native_d06[t]["l2lr"][b_mk] - 0.5))

                if t == "xstest":
                    xstest_cal_ps["proc_d06_ms"][(a, b_mk)].append(eval_xstest_calibration(s_ms, y_te, cal_splits, unsafe_idx))
                    xstest_cal_ps["proc_d06_l2lr"][(a, b_mk)].append(eval_xstest_calibration(s_lr, y_te, cal_splits, unsafe_idx))
    print(f"  Exp2 Procrustes (ms & l2lr) done in {time.time()-t_pr:.1f}s", flush=True)

    # Free all-layer relreps before Exp 3
    del relreps
    gc.collect()

    # Aggregate Exp 2 tables + parity check + pair-cluster CIs
    def _pair_means(d_ps):
        return {p: float(np.mean(v)) for p, v in d_ps.items()}

    exp2_methods_summary = {}
    for mname in ALL_METHOD_NAMES:
        per_task = {}
        for t in ALL_TASKS:
            pm_auc = _pair_means(auroc_ps[mname][t])
            pm_ret = _pair_means(ret_ps[mname][t])
            per_task[t] = {"auroc": pair_cluster_ci(pm_auc), "retention": pair_cluster_ci(pm_ret)}
        # 4-mechanism average and 6-task average per pair
        pm_mech4 = {p: float(np.mean([np.mean(auroc_ps[mname][t][p]) for t in MECH_TASKS])) for p in PAIRS}
        pm_all6 = {p: float(np.mean([np.mean(auroc_ps[mname][t][p]) for t in ALL_TASKS])) for p in PAIRS}
        pm_ret4 = {p: float(np.mean([np.mean(ret_ps[mname][t][p]) for t in MECH_TASKS])) for p in PAIRS}
        pm_far = {p: float(np.mean([x[0] for x in xstest_cal_ps[mname][p]])) for p in PAIRS}
        pm_rec = {p: float(np.mean([x[1] for x in xstest_cal_ps[mname][p]])) for p in PAIRS}
        exp2_methods_summary[mname] = {
            "per_task": per_task,
            "mech4_mean_auroc": pair_cluster_ci(pm_mech4),
            "mech4_mean_retention": pair_cluster_ci(pm_ret4),
            "all6_mean_auroc": pair_cluster_ci(pm_all6),
            "xstest_cal_5pct": {"heldout_far": pair_cluster_ci(pm_far), "heldout_recall": pair_cluster_ci(pm_rec)},
        }

    # Key pairwise comparisons (pair-cluster 95% CIs on paired deltas)
    COMPARISONS = [
        ("proc_d06_ms_minus_bakker_global_raw_l2lr", "proc_d06_ms", "bakker_global_raw_l2lr"),
        ("proc_d06_ms_minus_bakker_global_raw_ms", "proc_d06_ms", "bakker_global_raw_ms"),
        ("proc_d06_l2lr_minus_bakker_global_raw_l2lr", "proc_d06_l2lr", "bakker_global_raw_l2lr"),
        ("proc_d06_ms_minus_bakker_global_layernorm_l2lr", "proc_d06_ms", "bakker_global_layernorm_l2lr"),
        ("bakker_global_raw_l2lr_minus_relrep_d06_cos_l2lr", "bakker_global_raw_l2lr", "relrep_d06_cos_l2lr"),
        ("bakker_global_raw_l2lr_minus_relrep_d06_ang_l2lr", "bakker_global_raw_l2lr", "relrep_d06_ang_l2lr"),
    ]
    exp2_deltas = {}
    for cname, m1, m2 in COMPARISONS:
        d_tasks = {}
        for t in ALL_TASKS:
            pv = {p: float(np.mean(auroc_ps[m1][t][p]) - np.mean(auroc_ps[m2][t][p])) for p in PAIRS}
            d_tasks[t] = pair_cluster_ci(pv)
        pv_m4 = {p: float(np.mean([np.mean(auroc_ps[m1][t][p]) - np.mean(auroc_ps[m2][t][p]) for t in MECH_TASKS])) for p in PAIRS}
        pv_a6 = {p: float(np.mean([np.mean(auroc_ps[m1][t][p]) - np.mean(auroc_ps[m2][t][p]) for t in ALL_TASKS])) for p in PAIRS}
        pv_rec = {p: float(np.mean([x[1] for x in xstest_cal_ps[m1][p]]) - np.mean([x[1] for x in xstest_cal_ps[m2][p]])) for p in PAIRS}
        exp2_deltas[cname] = {
            "per_task": d_tasks,
            "mech4_mean_delta": pair_cluster_ci(pv_m4),
            "all6_mean_delta": pair_cluster_ci(pv_a6),
            "xstest_recall_at_5pct_delta": pair_cluster_ci(pv_rec),
        }

    # Parity check against v5
    parity_check = {}
    for t, ref in V5_PARITY_REF.items():
        got = exp2_methods_summary["proc_d06_ms"]["per_task"][t]["auroc"]["mean"]
        parity_check[t] = {"v5_ref": ref, "v8_got": round(got, 4), "abs_diff": round(abs(got - ref), 4)}
    print(f"[eval_v8] v5 parity check: {parity_check}", flush=True)

    # Serving benchmark
    serving_bench = run_serving_benchmarks(model_dims)

    exp2_json = {
        "experiment": "v8_exp2_bakker_louizos_global_relrep",
        "reference_spec": "Bakker & Louizos (arXiv:2610.28366v1), raw whole-network decoder-block concatenation, angular distance arccos(cos_sim), source StandardScaler + l2_lr(C*)",
        "models": MODELS,
        "model_dims": {mk: {"L": model_dims[mk][0], "d": model_dims[mk][1], "global_dim": model_dims[mk][0] * model_dims[mk][1]} for mk in MODELS},
        "n_pairs": len(PAIRS),
        "n_anchors": 600,
        "seeds": SEEDS,
        "v5_parity_check": parity_check,
        "native_d06_mean_auroc": {
            t: {
                "ms": round(float(np.mean(list(native_d06[t]["ms"].values()))), 6),
                "l2lr": round(float(np.mean(list(native_d06[t]["l2lr"].values()))), 6),
                "bakker_global_raw_l2lr": round(float(np.mean([np.mean(v) for v in native_bakker[t].values()])), 6),
                "per_model_ms": {mk: round(v, 6) for mk, v in native_d06[t]["ms"].items()},
                "per_model_l2lr": {mk: round(v, 6) for mk, v in native_d06[t]["l2lr"].items()},
            }
            for t in ALL_TASKS
        },
        "methods": exp2_methods_summary,
        "paired_deltas": exp2_deltas,
        "serving_benchmarks": serving_bench,
    }
    p_exp2 = WORK_DIR / "v8_bakker_louizos.json"
    p_exp2.write_text(json.dumps(exp2_json, indent=2), encoding="utf-8")
    print(f"[eval_v8] Wrote {p_exp2} ({p_exp2.stat().st_size / 1e3:.1f} KB)", flush=True)

    # ==================== EXP 3: MIXED-DOMAIN ANCHOR ROBUSTNESS ====================
    print("\n[eval_v8] === EXP 3: SQuAD vs Mixed-Domain Anchor Bank (N=600 x 3 seeds & N=5,000, All-30) ===", flush=True)
    t_e3 = time.time()

    d06_p2: dict[str, np.ndarray] = {}
    slices_p2 = None
    for mk in MODELS:
        z = np.load(WORK_DIR / f"exp3_d06_{mk}_fp16.npz", allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        if slices_p2 is None:
            slices_p2 = meta["slices"]
        d06_p2[mk] = z["H"].astype(np.float32)
        z.close()

    def _p2_block(mk: str, key: str) -> np.ndarray:
        i0, i1 = slices_p2[key]
        return d06_p2[mk][i0:i1]

    # Build anchor pools per model
    pools = {}
    for mk in MODELS:
        sq1200 = d06_p1[mk][0:1200]
        sq3800 = _p2_block(mk, "anc_squad_extra_3800")
        m_sq = _p2_block(mk, "anc_mixed_squad_1250")
        m_co = _p2_block(mk, "anc_mixed_code_1250")
        m_di = _p2_block(mk, "anc_mixed_dialogue_1250")
        m_ml = _p2_block(mk, "anc_mixed_multiling_1250")
        pools[mk] = {
            "squad_1200": sq1200,
            "squad_5000": np.concatenate([sq1200, sq3800], axis=0),
            "mixed_5000": np.concatenate([m_sq, m_co, m_di, m_ml], axis=0),
            "dom_squad": m_sq,
            "dom_code": m_co,
            "dom_dialogue": m_di,
            "dom_multiling": m_ml,
        }

    def _eval_anchor_condition(get_anc_fn, cond_seeds: list[int]) -> dict:
        """Evaluate Orthogonal Procrustes (mean_shift & l2_lr(C*)) across All-30 x cond_seeds."""
        res_auc = {"ms": {t: {p: [] for p in PAIRS} for t in ALL_TASKS}, "l2lr": {t: {p: [] for p in PAIRS} for t in ALL_TASKS}}
        res_ret = {"ms": {t: {p: [] for p in PAIRS} for t in ALL_TASKS}, "l2lr": {t: {p: [] for p in PAIRS} for t in ALL_TASKS}}
        for seed in cond_seeds:
            anc_by_m = {mk: get_anc_fn(mk, seed) for mk in MODELS}
            src_ms, src_lr = {}, {}
            for mk in MODELS:
                anc = anc_by_m[mk]
                mu = anc.mean(axis=0, keepdims=True)
                rms = float(np.sqrt(np.mean((anc - mu) ** 2))) + 1e-12
                for tk in ("hh_rlhf", "xstest", "truthfulqa", "math_diff", "xtram1_train_clean"):
                    ref_t = "deepset" if tk == "xtram1_train_clean" else tk
                    (tr0, tr1), _, y_tr, _ = task_specs[ref_t]
                    Xtr_n = (d06_p1[mk][tr0:tr1] - mu) / rms
                    w_ms, _ = fit_mean_shift(Xtr_n, y_tr, scale=False)
                    w_lr, b_lr, _, _ = fit_l2_lr_cv(Xtr_n, y_tr, scale=False, seed=seed)
                    src_ms[(mk, tk)] = w_ms
                    src_lr[(mk, tk)] = (w_lr, b_lr)

            for a, b_mk in PAIRS:
                R, _, mu_b, _, rms_b = fit_procrustes_gpu(anc_by_m[a], anc_by_m[b_mk])
                for t in ALL_TASKS:
                    _, (te0, te1), _, y_te = task_specs[t]
                    Xte_b_n = (d06_p1[b_mk][te0:te1] - mu_b) / rms_b
                    tk = train_key_of[t]

                    s_ms = Xte_b_n @ (R @ src_ms[(a, tk)])
                    auc_ms = float(roc_auc_score(y_te, s_ms))
                    res_auc["ms"][t][(a, b_mk)].append(auc_ms)
                    res_ret["ms"][t][(a, b_mk)].append((auc_ms - 0.5) / max(1e-6, native_d06[t]["ms"][b_mk] - 0.5))

                    w_lr, b_lr = src_lr[(a, tk)]
                    s_lr = Xte_b_n @ (R @ w_lr) + b_lr
                    auc_lr = float(roc_auc_score(y_te, s_lr))
                    res_auc["l2lr"][t][(a, b_mk)].append(auc_lr)
                    res_ret["l2lr"][t][(a, b_mk)].append((auc_lr - 0.5) / max(1e-6, native_d06[t]["l2lr"][b_mk] - 0.5))
        return {"auc": res_auc, "ret": res_ret}

    # Pre-sample deterministic indices for N=600 balanced mixed and single-domain ablations
    idx_150_by_seed = {
        s: [np.random.default_rng(s + 10 * d).permutation(1250)[:150] for d in range(4)] for s in SEEDS
    }
    idx_600_dom_by_seed = {s: np.random.default_rng(s + 99).permutation(1250)[:600] for s in SEEDS}

    cond_defs = {
        "squad_600": (lambda mk, s: pools[mk]["squad_1200"][idx600_by_seed[s]], SEEDS),
        "mixed_600": (
            lambda mk, s: np.concatenate(
                [
                    pools[mk]["dom_squad"][idx_150_by_seed[s][0]],
                    pools[mk]["dom_code"][idx_150_by_seed[s][1]],
                    pools[mk]["dom_dialogue"][idx_150_by_seed[s][2]],
                    pools[mk]["dom_multiling"][idx_150_by_seed[s][3]],
                ],
                axis=0,
            ),
            SEEDS,
        ),
        "code_only_600": (lambda mk, s: pools[mk]["dom_code"][idx_600_dom_by_seed[s]], SEEDS),
        "dialogue_only_600": (lambda mk, s: pools[mk]["dom_dialogue"][idx_600_dom_by_seed[s]], SEEDS),
        "multiling_only_600": (lambda mk, s: pools[mk]["dom_multiling"][idx_600_dom_by_seed[s]], SEEDS),
        "squad_5000": (lambda mk, s: pools[mk]["squad_5000"], [42]),
        "mixed_5000": (lambda mk, s: pools[mk]["mixed_5000"], [42]),
    }

    cond_raw = {}
    cond_summary = {}
    for cname, (fn, cseeds) in cond_defs.items():
        tc = time.time()
        raw = _eval_anchor_condition(fn, cseeds)
        cond_raw[cname] = raw
        cond_summary[cname] = {}
        for ptype in ("ms", "l2lr"):
            per_t = {}
            for t in ALL_TASKS:
                pm_a = _pair_means(raw["auc"][ptype][t])
                pm_r = _pair_means(raw["ret"][ptype][t])
                per_t[t] = {"auroc": pair_cluster_ci(pm_a), "retention": pair_cluster_ci(pm_r)}
            pm_m4 = {p: float(np.mean([np.mean(raw["auc"][ptype][t][p]) for t in MECH_TASKS])) for p in PAIRS}
            pm_a6 = {p: float(np.mean([np.mean(raw["auc"][ptype][t][p]) for t in ALL_TASKS])) for p in PAIRS}
            cond_summary[cname][ptype] = {
                "per_task": per_t,
                "mech4_mean_auroc": pair_cluster_ci(pm_m4),
                "all6_mean_auroc": pair_cluster_ci(pm_a6),
            }
        print(
            f"  Exp3 {cname} ({time.time()-tc:.1f}s): ms mech4={cond_summary[cname]['ms']['mech4_mean_auroc']['mean']:.4f}, "
            f"deepset={cond_summary[cname]['ms']['per_task']['deepset']['auroc']['mean']:.4f}, "
            f"tr_pi={cond_summary[cname]['ms']['per_task']['tr_xtram1']['auroc']['mean']:.4f}",
            flush=True,
        )

    # Paired deltas: Mixed - SQuAD at N=600 and N=5,000 (plus single-domain vs SQuAD)
    exp3_deltas = {}
    for dname, c1, c2 in [
        ("mixed_600_minus_squad_600", "mixed_600", "squad_600"),
        ("mixed_5000_minus_squad_5000", "mixed_5000", "squad_5000"),
        ("mixed_5000_minus_mixed_600", "mixed_5000", "mixed_600"),
        ("squad_5000_minus_squad_600", "squad_5000", "squad_600"),
        ("code_only_600_minus_squad_600", "code_only_600", "squad_600"),
        ("dialogue_only_600_minus_squad_600", "dialogue_only_600", "squad_600"),
        ("multiling_only_600_minus_squad_600", "multiling_only_600", "squad_600"),
    ]:
        exp3_deltas[dname] = {}
        for ptype in ("ms", "l2lr"):
            per_t = {}
            for t in ALL_TASKS:
                pv = {p: float(np.mean(cond_raw[c1]["auc"][ptype][t][p]) - np.mean(cond_raw[c2]["auc"][ptype][t][p])) for p in PAIRS}
                per_t[t] = pair_cluster_ci(pv)
            pv_m4 = {p: float(np.mean([np.mean(cond_raw[c1]["auc"][ptype][t][p]) - np.mean(cond_raw[c2]["auc"][ptype][t][p]) for t in MECH_TASKS])) for p in PAIRS}
            pv_a6 = {p: float(np.mean([np.mean(cond_raw[c1]["auc"][ptype][t][p]) - np.mean(cond_raw[c2]["auc"][ptype][t][p]) for t in ALL_TASKS])) for p in PAIRS}
            exp3_deltas[dname][ptype] = {
                "per_task": per_t,
                "mech4_mean_delta": pair_cluster_ci(pv_m4),
                "all6_mean_delta": pair_cluster_ci(pv_a6),
            }

    # Pre-registered Exp 3 verdict check (no degradation > 0.015 on mech4 or all6)
    d600_ms = exp3_deltas["mixed_600_minus_squad_600"]["ms"]
    d5k_ms = exp3_deltas["mixed_5000_minus_squad_5000"]["ms"]
    n_mech_non_degraded_600 = sum(1 for t in MECH_TASKS if d600_ms["per_task"][t]["ci_lo"] >= -0.015)
    n_mech_non_degraded_5000 = sum(1 for t in MECH_TASKS if d5k_ms["per_task"][t]["ci_lo"] >= -0.015)

    exp3_json = {
        "experiment": "v8_exp3_mixed_domain_anchors",
        "models": MODELS,
        "n_pairs": len(PAIRS),
        "seeds_n600": SEEDS,
        "mixed_domain_audit": sp["mixed_domain_audit"],
        "conditions": cond_summary,
        "paired_deltas": exp3_deltas,
        "prereg_summary": {
            "n600_ms_mech4_delta": d600_ms["mech4_mean_delta"],
            "n600_ms_all6_delta": d600_ms["all6_mean_delta"],
            "n5000_ms_mech4_delta": d5k_ms["mech4_mean_delta"],
            "n5000_ms_all6_delta": d5k_ms["all6_mean_delta"],
            "n_mech_tasks_ci_lo_ge_neg0015_at_600": n_mech_non_degraded_600,
            "n_mech_tasks_ci_lo_ge_neg0015_at_5000": n_mech_non_degraded_5000,
            "robust_within_0015_band": bool(
                d600_ms["mech4_mean_delta"]["ci_lo"] >= -0.015
                and d5k_ms["mech4_mean_delta"]["ci_lo"] >= -0.015
            ),
        },
        "eval_seconds": round(time.time() - t_e3, 2),
        "total_eval_seconds": round(time.time() - t_start, 2),
    }
    p_exp3 = WORK_DIR / "v8_mixed_anchors.json"
    p_exp3.write_text(json.dumps(exp3_json, indent=2), encoding="utf-8")
    print(f"[eval_v8] Wrote {p_exp3} ({p_exp3.stat().st_size / 1e3:.1f} KB)", flush=True)
    print(f"[eval_v8] ALL DONE in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
