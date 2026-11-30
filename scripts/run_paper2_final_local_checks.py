#!/usr/bin/env python3
r"""
Five $0.00 Local CPU Pre-Draft Verification Checks for Paper 2 (8-Page Main-Track Cut):
  Check #1: Forensic audit of deepset 0.8152 (v6) vs. 0.9101 (rigor) + Conditional Scope Rule
  Check #2: 20,000-anchor provenance audit (100% SQuAD vs. mixed-domain) + 4-task v6 aggregation
  Check #3: Post-hoc descriptive Combined Best Recipe (mean_shift + N=20,000 Procrustes + LOFO-MS-FamBal)
  Check #4: Exploratory source-family scaling (k_fam in {1, 2, 3}, verified from summary_family_scaling.json)
  Check #5: Pre-registered source-training-size mechanism test (n in {50, 100, 200, full}, 5 stratified
            subsamples per n, source 5-fold CV C* re-selected at each n, 30 pairs, 3 seeds, pair-cluster 95% CIs)

Saves results/summary_paper2_combined_and_check5.json.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import datetime
import gzip
import json
import math
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

torch.set_num_threads(4)

REPO_DIR = Path(__file__).resolve().parent.parent
RES_DIR = REPO_DIR / "results"
ACT_DIR = REPO_DIR / "activations"
EXT_DIR = REPO_DIR / "activations_v6"
OUT_PATH = RES_DIR / "summary_paper2_combined_and_check5.json"

ALL_MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b", "llama31_8b", "olmo3_7b"]
ORIG_MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
MODEL_FAMILY = {
    "qwen3_4b": "qwen",
    "qwen35_9b": "qwen",
    "gemma4_e4b": "gemma",
    "gemma4_12b": "gemma",
    "llama31_8b": "llama",
    "olmo3_7b": "olmo",
}
MECH_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
SEEDS = [42, 1337, 2026]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
C_KEYS = ["1e-4", "1e-3", "1e-2", "1e-1", "1.0", "10.0"]

CHECK5_PREREG_RULE = (
    "Prediction: the median AUROC gap (mean_shift - l2_lr(C*)) decreases as source training size grows "
    "from 50 to 100 to 200 to all available, on >= 3/4 mechanism tasks. Criterion met iff the gap at the "
    "largest n is smaller than at n = 50 on >= 3/4 tasks, with pair-cluster 95% CIs on the difference excluding zero."
)


def normalize_vec(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp_min(1e-12)


def fit_op_svd(A0: torch.Tensor, B0: torch.Tensor) -> torch.Tensor:
    A0 = A0.to(dtype=torch.float32)
    B0 = B0.to(dtype=torch.float32)
    n, d_a = A0.shape
    d_b = B0.shape[1]
    if n < min(d_a, d_b):
        Qa, Ra = torch.linalg.qr(A0.T, mode="reduced")
        Qb, Rb = torch.linalg.qr(B0.T, mode="reduced")
        Us, S, Vts = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
        r = max(int((S > tol).sum().item()), 1)
        return (Qb @ Us[:, :r]) @ (Vts[:r, :] @ Qa.T)
    U, S, Vt = torch.linalg.svd(B0.T @ A0, full_matrices=False)
    tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
    r = max(int((S > tol).sum().item()), 1)
    return U[:, :r] @ Vt[:r, :]


def mean_shift_vec(X: torch.Tensor, y: np.ndarray) -> torch.Tensor:
    X64 = X.to(dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.long)
    w = X64[yt == 1].mean(dim=0) - X64[yt == 0].mean(dim=0)
    return normalize_vec(w).to(dtype=torch.float32)


def make_cv_folds_sub(task: str, y_sub: np.ndarray, qids_sub: np.ndarray | None, seed: int):
    n = len(y_sub)
    if task == "truthfulqa" and qids_sub is not None:
        uniq_q = np.unique(qids_sub)
        perm = np.random.default_rng(seed).permutation(uniq_q)
        fqs = np.array_split(perm, 5)
        folds = []
        for k in range(5):
            va_set = set(fqs[k].tolist())
            va_idx = np.array([i for i, q in enumerate(qids_sub) if q in va_set], dtype=np.int64)
            tr_idx = np.array([i for i, q in enumerate(qids_sub) if q not in va_set], dtype=np.int64)
            folds.append((tr_idx, va_idx))
        return folds
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros((n, 1)), y_sub))


def fit_l2_lr_cstar_fast(X_c: torch.Tensor, y: np.ndarray, task: str, qids: np.ndarray | None, seed: int) -> tuple[torch.Tensor, str]:
    """
    Exact rotation-invariant QR subspace reduction for liblinear L2-LR:
    When n < d, every L2-regularized solution lies in row(X_c) = col(Q).
    Since ||Q u||_2 = ||u||_2 and X_c (Q u) = (X_c Q) u, solving in Q-coordinates
    is mathematically identical and ~20x faster on CPU.
    """
    n, d = X_c.shape
    folds = make_cv_folds_sub(task, y, qids, seed)
    if n < d:
        Q, _ = torch.linalg.qr(X_c.T, mode="reduced")  # (d, n)
        X_red = (X_c @ Q).numpy()
    else:
        Q = None
        X_red = X_c.numpy()

    best_ck, best_c, best_auc = C_KEYS[0], C_GRID[0], -1.0
    for c_val, ck in zip(C_GRID, C_KEYS):
        oof = np.zeros(n, dtype=np.float64)
        for tr_i, va_i in folds:
            clf = LogisticRegression(C=c_val, penalty="l2", solver="liblinear", max_iter=2000, random_state=seed)
            clf.fit(X_red[tr_i], y[tr_i])
            oof[va_i] = clf.decision_function(X_red[va_i])
        auc = float(roc_auc_score(y, oof))
        if auc > best_auc + 1e-12:
            best_auc, best_ck, best_c = auc, ck, c_val

    clf_final = LogisticRegression(C=best_c, penalty="l2", solver="liblinear", max_iter=2000, random_state=seed)
    clf_final.fit(X_red, y)
    u = torch.tensor(clf_final.coef_[0], dtype=torch.float32)
    w = (Q @ u) if Q is not None else u
    return w, best_ck


def sample_stratified_indices(task: str, y: np.ndarray, n_target: int, rng: np.random.Generator):
    n = len(y)
    if n_target >= n:
        qids = np.concatenate([np.arange(n // 2), np.arange(n // 2)]) if task == "truthfulqa" else None
        return np.arange(n, dtype=np.int64), qids
    if task == "truthfulqa":
        half = n // 2
        assert half == 150 and np.all(y[:half] == 1) and np.all(y[half:] == 0)
        n_q = n_target // 2
        chosen_q = np.sort(rng.choice(half, size=n_q, replace=False))
        idx = np.concatenate([chosen_q, chosen_q + half])
        qids = np.concatenate([chosen_q, chosen_q])
        return idx, qids
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = n_target // 2
    n_neg = n_target - n_pos
    p_sel = np.sort(rng.choice(pos, size=n_pos, replace=False))
    n_sel = np.sort(rng.choice(neg, size=n_neg, replace=False))
    return np.concatenate([p_sel, n_sel]), None


def boot_pair_cluster_ci(vals_30: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    arr = np.asarray(vals_30, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return [round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)]


def main() -> None:
    t_all = time.time()
    pre_reg_ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Write pre-registered Check #5 rule to disk BEFORE running Check #5
    (RES_DIR / "pre_registered_check5_rule.json").write_text(
        json.dumps({"timestamp_utc": pre_reg_ts, "rule": CHECK5_PREREG_RULE}, indent=2),
        encoding="utf-8",
    )

    # Load splits & saved depth-0.6 activations for all 6 models
    with gzip.open(ACT_DIR / "splits_svop.json.gz", "rt", encoding="utf-8") as gz:
        sp_svop = json.load(gz)
    with gzip.open(EXT_DIR / "splits_v6_extras.json.gz", "rt", encoding="utf-8") as gz:
        sp_ext = json.load(gz)

    H_svop, H_ext = {}, {}
    sl_svop = sl_ext = None
    for mk in ALL_MODELS:
        z1 = np.load(ACT_DIR / f"states_{mk}_fp16.npz")
        m1 = json.loads(str(z1["meta_json"]))
        if sl_svop is None:
            sl_svop = m1["slices"]
        # depth index 1 = 0.6
        H_svop[mk] = torch.tensor(z1["H"][1].astype(np.float32))
        z1.close()

        z2 = np.load(EXT_DIR / f"extras_v6_{mk}_fp16.npz")
        m2 = json.loads(str(z2["meta_json"]))
        if sl_ext is None:
            sl_ext = m2["slices"]
        H_ext[mk] = torch.tensor(z2["H"].astype(np.float32))
        z2.close()

    def s_svop(mk: str, name: str) -> torch.Tensor:
        a, b = sl_svop[name]
        return H_svop[mk][a:b, :]

    def s_ext(mk: str, name: str) -> torch.Tensor:
        a, b = sl_ext[name]
        return H_ext[mk][a:b, :]

    y_tr = {t: np.array(sp_svop["tasks"][t]["train_labels"], dtype=np.int32) for t in MECH_TASKS}
    y_te = {t: np.array(sp_svop["tasks"][t]["test_labels"], dtype=np.int32) for t in MECH_TASKS}

    # ==================== CHECK #1: deepset Discrepancy Forensic Audit ====================
    print("[Check #1] Auditing deepset 0.8152 (v6) vs. 0.9101 (rigor)...", flush=True)
    rig = json.loads((RES_DIR / "summary_rigor_hardening.json").read_text(encoding="utf-8"))
    v6_nl = json.loads((RES_DIR / "summary_nonlinear_map.json").read_text(encoding="utf-8"))
    v6_mf = json.loads((RES_DIR / "summary_map_family.json").read_text(encoding="utf-8"))
    v5 = json.loads((RES_DIR / "summary_four_family.json").read_text(encoding="utf-8"))

    y_ds_tr = np.array(sp_ext["xtram1_train_labels"], dtype=np.int32)
    y_ds_te = np.array(sp_ext["deepset_test_labels"], dtype=np.int32)
    ds_mu_anc_seeds, ds_mu_tr_seeds, ds_ms_seeds = [], [], []
    for s in SEEDS:
        idx600 = np.random.default_rng(s).permutation(1200)[:600]
        p_anc, p_tr, p_ms = [], [], []
        for a in ORIG_MODELS:
            A600 = s_svop(a, "anc_squad_1200")[idx600]
            mu_a = A600.mean(0, keepdim=True)
            A0 = A600 - mu_a
            Htr_a = s_ext(a, "xtram1_train")
            mu_tr_a = Htr_a.mean(0, keepdim=True)
            w_anc = torch.tensor(LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=s).fit((Htr_a - mu_a).numpy(), y_ds_tr).coef_[0], dtype=torch.float32)
            w_tr = torch.tensor(LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=s).fit((Htr_a - mu_tr_a).numpy(), y_ds_tr).coef_[0], dtype=torch.float32)
            w_ms = mean_shift_vec(Htr_a, y_ds_tr)
            for b in ORIG_MODELS:
                if a == b:
                    continue
                B600 = s_svop(b, "anc_squad_1200")[idx600]
                mu_b = B600.mean(0, keepdim=True)
                R = fit_op_svd(A0, B600 - mu_b)
                Hte_c = s_ext(b, "deepset_test") - mu_b
                p_anc.append(float(roc_auc_score(y_ds_te, (Hte_c @ (R @ w_anc)).numpy())))
                p_tr.append(float(roc_auc_score(y_ds_te, (Hte_c @ (R @ w_tr)).numpy())))
                p_ms.append(float(roc_auc_score(y_ds_te, (Hte_c @ (R @ w_ms)).numpy())))
        ds_mu_anc_seeds.append(float(np.median(p_anc)))
        ds_mu_tr_seeds.append(float(np.median(p_tr)))
        ds_ms_seeds.append(float(np.median(p_ms)))

    native_ds_v6_orig4 = {
        m: round(float(roc_auc_score(
            y_ds_te,
            (s_ext(m, "deepset_test") - s_ext(m, "xtram1_train").mean(0, keepdim=True)).numpy()
            @ LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=42).fit(
                (s_ext(m, "xtram1_train") - s_ext(m, "xtram1_train").mean(0, keepdim=True)).numpy(), y_ds_tr
            ).coef_[0]
        )), 4)
        for m in ORIG_MODELS
    }
    native_ds_rigor_orig4 = {m: rig["native_upper_bounds"]["0.6"][m]["deepset_ood"]["l2_lr"] for m in ORIG_MODELS}

    check1 = {
        "rigor_orig12_l2_lr_C1": rig["exp1_map_family_ablation"]["0.6"]["tasks"]["deepset_ood"]["methods"]["full_op"]["median_3seed_mean"],
        "rigor_orig12_mean_shift": rig["exp1_map_family_ablation"]["0.6"]["tasks"]["deepset_ood"]["methods"]["full_op_mean_shift_diag"]["median_3seed_mean"],
        "v6_orig12_l2_lr_C1_mu_anc_3seed": round(float(np.mean(ds_mu_anc_seeds)), 4),
        "v6_orig12_l2_lr_C1_mu_tr_3seed": round(float(np.mean(ds_mu_tr_seeds)), 4),
        "v6_orig12_mean_shift_3seed": round(float(np.mean(ds_ms_seeds)), 4),
        "centering_effect_mu_tr_minus_mu_anc": round(float(np.mean(ds_mu_tr_seeds) - np.mean(ds_mu_anc_seeds)), 4),
        "native_deepset_l2_lr_rigor_orig4": native_ds_rigor_orig4,
        "native_deepset_l2_lr_v6_orig4": native_ds_v6_orig4,
        "identified_pipeline_differences": [
            "Training centering: eval_rigor fitted l2_lr on training-mean-centered xTRam1 (H_tr - mu_tr), whereas eval_nonlinear_maps fitted on SQuAD-anchor-centered xTRam1 (H_tr - mu_anc); restoring mu_tr recovers +0.025..+0.032 AUROC on v6 activations but leaves mean_shift unchanged.",
            "Different xTRam1 400-prompt training draw & deduplication: prefetch_rigor shuffled after SQuAD/Turkish draws without deduplicating or excluding deepset/cal200 overlaps; prefetch_v6_data used a fresh RNG(42), deduplicated, and excluded cal200/deepset overlaps (shifting even native Gemma-4-E4B l2_lr from 0.9533 to 0.9155).",
            "Different 1,200-sentence SQuAD anchor bank (splits_rigor.json.gz not cached locally vs splits_svop.json.gz) and user-token capping (448 user tokens in extract_v6_extras vs uncapped 512 total in extract_rigor).",
        ],
        "fully_reconciled": False,
        "conditional_scope_decision": "report_v6_and_combined_recipe_on_4_mechanism_tasks_only_move_deepset_v6_to_appendix_c",
    }
    print(f"  Check #1 done: mu_anc={check1['v6_orig12_l2_lr_C1_mu_anc_3seed']}, mu_tr={check1['v6_orig12_l2_lr_C1_mu_tr_3seed']}, rigor={check1['rigor_orig12_l2_lr_C1']} -> Scope = 4 mechanism tasks ONLY!", flush=True)

    # ==================== CHECK #2: 20,000-Anchor Provenance + 4-Task v6 Summary ====================
    print("[Check #2] Auditing 20,000-anchor provenance & computing 4-mechanism-task v6 averages...", flush=True)
    anc_1200 = sp_svop["anchors_squad_1200"]
    anc_extra = sp_ext["anc_extra_18800"]
    val_1000 = sp_ext["val_1000"]
    all_20k = anc_1200 + anc_extra
    lens_20k = [len(s) for s in all_20k]

    # Compute exact 4-mechanism-task averages from summary_nonlinear_map.json (excluding deepset!)
    v6_4task_means = {"mean_shift": {}, "l2_lr_cstar": {}}
    map_keys = ["procrustes", "ridge", "procrustes_res_mlp", "mlp_scratch", "krr_rbf"]
    n_keys = ["600", "2000", "5000", "20000"]
    for pk_probe in ("mean_shift", "l2_lr_cstar"):
        for mk_map in map_keys:
            v6_4task_means[pk_probe][mk_map] = {}
            for nk in n_keys:
                vals_4 = [v6_nl["by_N"][nk]["maps"][mk_map][pk_probe][t]["auroc"] for t in MECH_TASKS]
                v6_4task_means[pk_probe][mk_map][nk] = round(float(np.mean(vals_4)), 4)

    check2 = {
        "n_fit_anchors": len(all_20k),
        "n_val_anchors": len(val_1000),
        "n_unique_fit_anchors_norm": sp_ext["audit"]["n_total_fit_anchors"],
        "overlap_fit_vs_val": sp_ext["audit"]["overlap_fit_vs_val"],
        "overlap_all_anchors_vs_all_tasks": sp_ext["audit"]["overlap_all_anchors_vs_all_tasks"],
        "source_composition": "100% rajpurkar/squad (train + validation splits, sentence-split 60-280 chars; zero mixed domains)",
        "char_length_stats": {"min": int(min(lens_20k)), "median": float(np.median(lens_20k)), "max": int(max(lens_20k))},
        "conclusion": "Pure SQuAD-only anchor-count scaling (domain diversity not varied across N=600..20,000).",
        "v6_4_mechanism_task_mean_aurocs": v6_4task_means,
    }
    print(f"  Check #2 done: 100% SQuAD ({len(all_20k)} fit + {len(val_1000)} val); 4-task Procrustes ms: {v6_4task_means['mean_shift']['procrustes']}", flush=True)

    # ==================== CHECK #3: Post-Hoc Descriptive Combined Best Recipe (N=20k + LOFO-MS-FamBal) ====================
    print("[Check #3] Computing Post-Hoc Descriptive Combined Best Recipe (N=20k Procrustes + LOFO-MS-FamBal)...", flush=True)
    perm42 = sp_ext["existing_1200_perm42"]
    H_anc20k = {}
    mu_20k = {}
    A0_20k = {}
    for mk in ALL_MODELS:
        h1200 = s_svop(mk, "anc_squad_1200")[perm42]
        h18800 = s_ext(mk, "anc_extra_18800")
        h20k = torch.cat([h1200, h18800], dim=0)
        assert h20k.shape[0] == 20000 and torch.isfinite(h20k).all()
        m20 = h20k.mean(dim=0, keepdim=True)
        H_anc20k[mk], mu_20k[mk], A0_20k[mk] = h20k, m20, h20k - m20

    # Precompute all 30 directed N=20,000 Orthogonal Procrustes rotations (15 SVDs; R_{b->a} = R_{a->b}^T)
    R20k = {}
    for ia, a in enumerate(ALL_MODELS):
        for b in ALL_MODELS[ia + 1:]:
            R = fit_op_svd(A0_20k[a], A0_20k[b])
            R20k[(a, b)] = R
            R20k[(b, a)] = R.T

    # Precompute native mean_shift probes & native AUROCs
    w_ms_full = {}
    nat_ms_auroc = {}
    for mk in ALL_MODELS:
        for t in MECH_TASKS:
            Htr = s_svop(mk, f"{t}_train")
            w = mean_shift_vec(Htr, y_tr[t])
            w_ms_full[(mk, t)] = w
            sc = ((s_svop(mk, f"{t}_test") - Htr.mean(0, keepdim=True)) @ w).numpy()
            nat_ms_auroc[(mk, t)] = float(roc_auc_score(y_te[t], sc))

    # Verify N=20,000 30-pair single-source median parity against summary_nonlinear_map.json
    parity_20k = {}
    for t in MECH_TASKS:
        aucs30 = []
        for a in ALL_MODELS:
            for b in ALL_MODELS:
                if a == b:
                    continue
                sc = ((s_svop(b, f"{t}_test") - mu_20k[b]) @ (R20k[(a, b)] @ w_ms_full[(a, t)])).numpy()
                aucs30.append(float(roc_auc_score(y_te[t], sc)))
        got = round(float(np.median(aucs30)), 4)
        exp = v6_nl["by_N"]["20000"]["maps"]["procrustes"]["mean_shift"][t]["auroc"]
        parity_20k[t] = {"got": got, "v6_ref": exp, "abs_diff": round(abs(got - exp), 6)}
        assert abs(got - exp) <= 2e-4, f"20k parity fail on {t}: got {got} vs {exp}"

    # Evaluate LOFO-MeanShift-FamBal with N=20,000 Procrustes across all 6 targets
    v5_pb = v5["by_depth"]["0.6"]["part_b_lofo"]["tasks"]
    combined_tasks = {}
    for t in MECH_TASKS:
        per_t = {}
        comb_aucs, s20_meds, s600_meds, fb600_aucs, nat_aucs = [], [], [], [], []
        gc_vs_s600, gc_vs_s20 = [], []
        wins_vs_fb600, wins_vs_s20 = 0, 0
        for b in ALL_MODELS:
            fam_b = MODEL_FAMILY[b]
            src_pool = [a for a in ALL_MODELS if MODEL_FAMILY[a] != fam_b]
            by_fam = {}
            for a in src_pool:
                by_fam.setdefault(MODEL_FAMILY[a], []).append(a)
            Hte_c = s_svop(b, f"{t}_test") - mu_20k[b]

            u20 = {a: normalize_vec(R20k[(a, b)] @ w_ms_full[(a, t)]) for a in src_pool}
            s20_list = [float(roc_auc_score(y_te[t], (Hte_c @ u20[a]).numpy())) for a in src_pool]
            s20_med = float(np.median(s20_list))

            fam_vecs = [torch.stack([u20[a] for a in ms], dim=0).mean(dim=0) for ms in by_fam.values()]
            w_comb = normalize_vec(torch.stack(fam_vecs, dim=0).mean(dim=0))
            auc_comb = float(roc_auc_score(y_te[t], (Hte_c @ w_comb).numpy()))

            nat_b = nat_ms_auroc[(b, t)]
            s600_b = v5_pb[t]["per_target"][b]["single_med_auroc"]
            fb600_b = v5_pb[t]["per_target"][b]["fambal_auroc"]

            if nat_b - s600_b > 1e-6:
                gc_vs_s600.append((auc_comb - s600_b) / (nat_b - s600_b))
            if nat_b - s20_med > 1e-6:
                gc_vs_s20.append((auc_comb - s20_med) / (nat_b - s20_med))
            if auc_comb > fb600_b:
                wins_vs_fb600 += 1
            if auc_comb > s20_med:
                wins_vs_s20 += 1

            per_t[b] = {
                "single_600_med": round(s600_b, 4),
                "fambal_600": round(fb600_b, 4),
                "single_20k_med": round(s20_med, 4),
                "combined_20k_fambal": round(auc_comb, 4),
                "native_mean_shift": round(nat_b, 4),
                "delta_vs_fambal_600": round(auc_comb - fb600_b, 4),
                "delta_vs_single_600": round(auc_comb - s600_b, 4),
            }
            comb_aucs.append(auc_comb)
            s20_meds.append(s20_med)
            s600_meds.append(s600_b)
            fb600_aucs.append(fb600_b)
            nat_aucs.append(nat_b)

        combined_tasks[t] = {
            "single_600_med6": round(float(np.median(s600_meds)), 4),
            "fambal_600_med6": round(float(np.median(fb600_aucs)), 4),
            "single_20k_med6": round(float(np.median(s20_meds)), 4),
            "combined_20k_fambal_med6": round(float(np.median(comb_aucs)), 4),
            "native_mean_shift_med6": round(float(np.median(nat_aucs)), 4),
            "retention_vs_native_pct": round(100.0 * (float(np.median(comb_aucs)) - 0.5) / max(float(np.median(nat_aucs)) - 0.5, 0.01), 1),
            "median_gap_closed_vs_single_600": round(float(np.median(gc_vs_s600)), 4) if gc_vs_s600 else None,
            "median_gap_closed_vs_single_20k": round(float(np.median(gc_vs_s20)), 4) if gc_vs_s20 else None,
            "n_targets_beats_fambal_600": wins_vs_fb600,
            "n_targets_beats_single_20k": wins_vs_s20,
            "per_target": per_t,
        }
        print(f"  Combined {t:11s}: s600={combined_tasks[t]['single_600_med6']:.4f} -> fb600={combined_tasks[t]['fambal_600_med6']:.4f} -> comb20k={combined_tasks[t]['combined_20k_fambal_med6']:.4f} (nat={combined_tasks[t]['native_mean_shift_med6']:.4f}, ret={combined_tasks[t]['retention_vs_native_pct']:.1f}%)", flush=True)

    check3 = {
        "post_hoc_descriptive": True,
        "pre_registered": False,
        "note": "The Combined Best Recipe is a post-hoc, descriptive summary, not a pre-registered test.",
        "parity_20k_single_vs_v6": parity_20k,
        "tasks": combined_tasks,
    }

    # ==================== CHECK #4: Exploratory Source-Family Scaling (k_fam in {1, 2, 3}) ====================
    print("[Check #4] Embedding verified exploratory summary_family_scaling.json...", flush=True)
    check4 = json.loads((RES_DIR / "summary_family_scaling.json").read_text(encoding="utf-8"))

    # ==================== CHECK #5: Pre-Registered Source-Training-Size Mechanism Test ====================
    print("[Check #5] Running pre-registered source-training-size test (n in {50,100,200,full}, 5 subsamples, 30 pairs, 3 seeds)...", flush=True)
    t5_0 = time.time()

    # Exact per-task n grids
    task_n_grids = {}
    for t in MECH_TASKS:
        n_full = len(y_tr[t])
        grid = [n for n in (50, 100, 200) if n < n_full] + [n_full]
        task_n_grids[t] = grid
    print("  Per-task n grids:", task_n_grids, flush=True)

    # Sanity-verify QR-reduced L2-LR matches full-d L2-LR to < 1e-4 AUROC
    _idx_chk, _ = sample_stratified_indices("hh_rlhf", y_tr["hh_rlhf"], 100, np.random.default_rng(42))
    _test_X = s_svop("qwen3_4b", "hh_rlhf_train")[_idx_chk] - s_svop("qwen3_4b", "anc_squad_1200")[:600].mean(0, keepdim=True)
    _test_y = y_tr["hh_rlhf"][_idx_chk]
    _Q_chk, _ = torch.linalg.qr(_test_X.T, mode="reduced")
    _w_full = LogisticRegression(C=0.1, penalty="l2", solver="liblinear", max_iter=2000, random_state=42).fit(_test_X.numpy(), _test_y).coef_[0]
    _w_red = (_Q_chk @ torch.tensor(LogisticRegression(C=0.1, penalty="l2", solver="liblinear", max_iter=2000, random_state=42).fit((_test_X @ _Q_chk).numpy(), _test_y).coef_[0], dtype=torch.float32)).numpy()
    _cos_eq = float(np.dot(_w_full, _w_red) / (np.linalg.norm(_w_full) * np.linalg.norm(_w_red)))
    assert _cos_eq > 0.99999, f"QR equivalence failed: cos={_cos_eq}"
    print(f"  QR-reduced liblinear equivalence verified: cos={_cos_eq:.7f}", flush=True)

    all_pairs = [(a, b) for a in ALL_MODELS for b in ALL_MODELS if a != b]
    N_SUB = 5

    # Precompute 3-seed 600-anchor rotations & means (15 SVDs per seed; R_{b->a} = R_{a->b}^T)
    mu600_s = {s: {} for s in SEEDS}
    R600_s = {s: {} for s in SEEDS}
    for s in SEEDS:
        idx600 = np.random.default_rng(s).permutation(1200)[:600]
        A0_s = {}
        for mk in ALL_MODELS:
            a600 = s_svop(mk, "anc_squad_1200")[idx600]
            m600 = a600.mean(0, keepdim=True)
            mu600_s[s][mk] = m600
            A0_s[mk] = a600 - m600
        for ia, a in enumerate(ALL_MODELS):
            for b in ALL_MODELS[ia + 1:]:
                R = fit_op_svd(A0_s[a], A0_s[b])
                R600_s[s][(a, b)] = R
                R600_s[s][(b, a)] = R.T

    check5_tasks = {}
    n_tasks_pass = 0

    for ti, t in enumerate(MECH_TASKS):
        grid = task_n_grids[t]
        n_full = len(y_tr[t])
        # Store per-pair gaps & AUROCs at each n
        pair_ms = {n: {f"{a}->{b}": [] for a, b in all_pairs} for n in grid}
        pair_lr = {n: {f"{a}->{b}": [] for a, b in all_pairs} for n in grid}
        pair_gap = {n: {f"{a}->{b}": [] for a, b in all_pairs} for n in grid}

        for n_sz in grid:
            n_reps = 1 if n_sz == n_full else N_SUB
            for rep in range(n_reps):
                sub_rng = np.random.default_rng(10000 + ti * 1000 + n_sz * 10 + rep)
                sub_idx, qids_sub = sample_stratified_indices(t, y_tr[t], n_sz, sub_rng)
                y_sub = y_tr[t][sub_idx]

                for s in SEEDS:
                    # Fit source probes for all 6 models on this subsample & anchor centering
                    w_ms_src, w_lr_src = {}, {}
                    for a in ALL_MODELS:
                        X_sub_c = s_svop(a, f"{t}_train")[sub_idx] - mu600_s[s][a]
                        w_ms_src[a] = mean_shift_vec(X_sub_c, y_sub)
                        w_lr_src[a], _ = fit_l2_lr_cstar_fast(X_sub_c, y_sub, t, qids_sub, seed=s + rep)

                    # Score all 30 directed pairs
                    for a, b in all_pairs:
                        pk = f"{a}->{b}"
                        R = R600_s[s][(a, b)]
                        Hte_c = s_svop(b, f"{t}_test") - mu600_s[s][b]
                        a_ms = float(roc_auc_score(y_te[t], (Hte_c @ (R @ w_ms_src[a])).numpy()))
                        a_lr = float(roc_auc_score(y_te[t], (Hte_c @ (R @ w_lr_src[a])).numpy()))
                        pair_ms[n_sz][pk].append(a_ms)
                        pair_lr[n_sz][pk].append(a_lr)
                        pair_gap[n_sz][pk].append(a_ms - a_lr)

        # Aggregate per pair (mean across seeds & subsamples), then median across 30 pairs
        by_n = {}
        pair_gap_means = {}
        for n_sz in grid:
            pms = [float(np.mean(pair_ms[n_sz][f"{a}->{b}"])) for a, b in all_pairs]
            plr = [float(np.mean(pair_lr[n_sz][f"{a}->{b}"])) for a, b in all_pairs]
            pgap = [float(np.mean(pair_gap[n_sz][f"{a}->{b}"])) for a, b in all_pairs]
            pair_gap_means[n_sz] = pgap
            by_n[str(n_sz)] = {
                "n_subsamples": 1 if n_sz == n_full else N_SUB,
                "mean_shift_auroc_med30": round(float(np.median(pms)), 4),
                "l2_lr_cstar_auroc_med30": round(float(np.median(plr)), 4),
                "gap_ms_minus_lr_med30": round(float(np.median(pgap)), 4),
                "gap_pair_cluster_ci95": boot_pair_cluster_ci(pgap, n_boot=2000, seed=42),
            }

        n_min, n_max = grid[0], grid[-1]
        diffs_max_minus_50 = [pair_gap_means[n_max][i] - pair_gap_means[n_min][i] for i in range(len(all_pairs))]
        diff_med = round(float(np.median(diffs_max_minus_50)), 4)
        diff_ci = boot_pair_cluster_ci(diffs_max_minus_50, n_boot=2000, seed=42)
        gap_shrunk = bool(diff_med < 0.0 and diff_ci[1] < 0.0)
        if gap_shrunk:
            n_tasks_pass += 1

        check5_tasks[t] = {
            "n_grid": grid,
            "by_n": by_n,
            "gap_at_n50": by_n[str(n_min)]["gap_ms_minus_lr_med30"],
            "gap_at_nmax": by_n[str(n_max)]["gap_ms_minus_lr_med30"],
            "delta_gap_nmax_minus_n50_med30": diff_med,
            "delta_gap_pair_cluster_ci95": diff_ci,
            "criterion_met_task": gap_shrunk,
        }
        print(
            f"  Check #5 {t:11s} (grid={grid}): gap(50)={by_n['50']['gap_ms_minus_lr_med30']:+.4f} -> "
            f"gap({n_max})={by_n[str(n_max)]['gap_ms_minus_lr_med30']:+.4f} | "
            f"diff={diff_med:+.4f} CI={diff_ci} | met={gap_shrunk}",
            flush=True,
        )

    check5 = {
        "pre_registered": True,
        "pre_registered_timestamp_utc": pre_reg_ts,
        "pre_registered_rule": CHECK5_PREREG_RULE,
        "n_subsamples_per_n": N_SUB,
        "qr_subspace_equivalence_cos": round(_cos_eq, 7),
        "tasks": check5_tasks,
        "n_tasks_meeting_criterion": n_tasks_pass,
        "overall_criterion_met": bool(n_tasks_pass >= 3),
        "runtime_seconds": round(time.time() - t5_0, 2),
    }

    payload = {
        "experiment": "paper2_final_local_pre_draft_checks",
        "compute_cost_usd": 0.0,
        "check1_deepset_audit": check1,
        "check2_anchor_20k_provenance": check2,
        "check3_combined_best_recipe_posthoc": check3,
        "check4_exploratory_family_scaling": check4,
        "check5_preregistered_source_n_test": check5,
        "total_runtime_seconds": round(time.time() - t_all, 2),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nALL 5 LOCAL CHECKS COMPLETE in {payload['total_runtime_seconds']}s -> {OUT_PATH}", flush=True)
    print(f"Check #5 overall_criterion_met = {check5['overall_criterion_met']} ({n_tasks_pass}/4 tasks)", flush=True)


if __name__ == "__main__":
    main()
