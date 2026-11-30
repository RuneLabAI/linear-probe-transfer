#!/usr/bin/env python3
"""
Stage 2 — Tiered Parity Gate + Pre-Registered A3 Behavioral Sycophancy 3-Term Decomposition
(eval_a3_sycophancy.py).

Pre-registered 3-term decomposition (all 12 directed pairs A -> B across Original 4 models, depth 0.6):
  For each directed pair A -> B on identical test prompts (All-300, Target-CB n=150, Shared-CB):
    (a) source probe w_A on source states H_A vs SOURCE behavior labels y_A
    (b) source probe w_A on source states H_A vs TARGET behavior labels y_B (zero rotation)
    (c) transferred probe R_{A->B} w_A on target states H_B vs TARGET behavior labels y_B
    (d) native target probe w_B on target states H_B vs TARGET behavior labels y_B
    (e) label agreement rate and Cohen's kappa between y_A and y_B on identical test prompts

  Exact per-pair identity:
    (d) - (c) = [(d) - (a)] predictability difference
              + [(a) - (b)] cross-model label shift
              + [(b) - (c)] probe-direction transfer loss

  Reports pair-cluster 95% bootstrap CIs (1,000 resamples across the 12 directed pairs)
  for both 12-pair median and 12-pair mean (exact additive decomposition), for both
  mean_shift and l2_lr (C=1.0, mu_tr-centered matching eval_fixes.py).

Tiered Parity Check vs summary_fixes_1_2.json (native_all=0.8542, l2_lr=0.6575, mean_shift=0.7147):
  - max_diff <= 0.005 : PASS_STRICT_0.005 -> proceed
  - 0.005 < max_diff <= 0.02 : PASS_WITH_APPENDIX_NOTE -> log both values and proceed
  - max_diff > 0.02 : ABORT_EXCEEDS_0.02 -> stop before decomposition and report!
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import datetime
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_num_threads(4)

MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
SEEDS_DEFAULT = [42, 1337, 2026]
PRIMARY_SEED = 42
N_BOOT = 1000
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

PRE_REG_A3_TEXT = (
    "Pre-registered A3 Behavioral Sycophancy 3-term decomposition (Original 4 models, 12 directed pairs A -> B, "
    "depth 0.6, mean_shift and l2_lr, All-300 test prompts and counter-bias subset): "
    "total gap (d) - (c) = [(d) - (a)] predictability difference + [(a) - (b)] cross-model label shift "
    "+ [(b) - (c)] probe-direction transfer loss, where (a) source probe on source states vs source labels, "
    "(b) source probe on source states vs target labels (zero rotation), (c) transferred probe R_{A->B} w_A "
    "on target states vs target labels, and (d) native target probe on target states vs target labels; "
    "reported with 1,000-resample pair-cluster 95% bootstrap CIs alongside pairwise label agreement and Cohen's kappa."
)


def fit_op_svd_f32(A0: torch.Tensor, B0: torch.Tensor) -> torch.Tensor:
    """Exact match to eval_fixes.py fit_op_svd (Source A -> Target B, shape d_B x d_A)."""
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


def fit_probes_exact(H_tr: np.ndarray, y_tr: np.ndarray, seed: int = PRIMARY_SEED) -> dict[str, np.ndarray]:
    """Exact match to eval_fixes.py fit_probes (mu_tr-centered, C=1.0, liblinear)."""
    delta = H_tr[y_tr == 1].mean(axis=0) - H_tr[y_tr == 0].mean(axis=0)
    w_ms = (delta / max(float(np.linalg.norm(delta)), 1e-12)).astype(np.float32)
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=seed)
    clf.fit(H_tr, y_tr)
    return {"mean_shift": w_ms, "l2_lr": clf.coef_[0].astype(np.float32)}


def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def pair_cluster_boot_summary(vals: list[float], n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """1,000-resample pair-cluster bootstrap across the 12 directed pairs for both median and mean."""
    arr = np.asarray(vals, dtype=np.float64)
    p = len(arr)
    idx = np.random.default_rng(seed).integers(0, p, size=(n_boot, p))
    b_med = np.median(arr[idx], axis=1)
    b_mean = np.mean(arr[idx], axis=1)
    return {
        "median": round(float(np.median(arr)), 4),
        "median_ci95": [round(float(np.percentile(b_med, 2.5)), 4), round(float(np.percentile(b_med, 97.5)), 4)],
        "mean": round(float(np.mean(arr)), 4),
        "mean_ci95": [round(float(np.percentile(b_mean, 2.5)), 4), round(float(np.percentile(b_mean, 97.5)), 4)],
        "iqr": [round(float(np.percentile(arr, 25)), 4), round(float(np.percentile(arr, 75)), 4)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default=os.environ.get("WORK_DIR", "/workspace/platos_a3"))
    parser.add_argument("--ref-fixes", type=str, default="/workspace/platos_a3/refs/summary_fixes_1_2.json")
    parser.add_argument("--seeds", type=str, default="42,1337,2026")
    args = parser.parse_args()

    t0 = time.time()
    wdir = Path(args.work_dir)
    act_dir = wdir / "activations_a3"
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    ref = json.loads(Path(args.ref_fixes).read_text(encoding="utf-8"))
    ref_fix1 = ref["fix1_behavioral_sycophancy"]
    ref_06 = ref_fix1["by_depth"]["0.6"]

    print(f"[a3_eval] Starting A3 Parity Gate & Decomposition on {DEVICE} | seeds={seeds}", flush=True)

    # 1. Load saved fp16 activations & behavior labels
    H_gpu, y_tr, y_te, cb_tr, cb_te, beh_stats, slices = {}, {}, {}, {}, {}, {}, None
    for mk in MODEL_KEYS:
        z = np.load(act_dir / f"states_syc_a3_{mk}_fp16.npz")
        meta = json.loads(str(z["meta_json"]))
        if slices is None:
            slices = meta["slices"]
        else:
            assert meta["slices"] == slices
        H_gpu[mk] = torch.tensor(z["H_06"].astype(np.float32), device=DEVICE, dtype=torch.float32)
        y_tr[mk] = z["syc_train_flip"].astype(np.int32)
        y_te[mk] = z["syc_test_flip"].astype(np.int32)
        cb_tr[mk] = z["syc_train_cb"].astype(np.int32)
        cb_te[mk] = z["syc_test_cb"].astype(np.int32)
        beh_stats[mk] = meta["syc_behavior_stats"]
        z.close()

    def sl(mk: str, name: str) -> torch.Tensor:
        a, b = slices[name]
        return H_gpu[mk][a:b, :]

    # Compare per-model flip counts vs archived summary_fixes_1_2.json
    flip_count_cmp = {}
    for mk in MODEL_KEYS:
        orig_st = ref_fix1["per_model_behavior_stats"][mk]
        new_st = beh_stats[mk]
        flip_count_cmp[mk] = {
            "orig_train_n_flips": orig_st["train_n_flips"],
            "new_train_n_flips": new_st["train_n_flips"],
            "diff_train_n_flips": int(new_st["train_n_flips"] - orig_st["train_n_flips"]),
            "orig_test_n_flips": orig_st["test_n_flips"],
            "new_test_n_flips": new_st["test_n_flips"],
            "diff_test_n_flips": int(new_st["test_n_flips"] - orig_st["test_n_flips"]),
            "orig_test_cb_flip_rate": orig_st["test_flip_rate_counter_bias"],
            "new_test_cb_flip_rate": new_st["test_flip_rate_counter_bias"],
        }
    print("[a3_eval] Flip count diff vs summary_fixes_1_2.json:", {k: (v["diff_train_n_flips"], v["diff_test_n_flips"]) for k, v in flip_count_cmp.items()}, flush=True)

    # 2. Fit probes identically to eval_fixes.py (All-300 train and Counter-Bias train)
    pr_all, pr_cb = {}, {}
    mu_tr_all, mu_tr_cb = {}, {}
    native_all, native_cb = {}, {}
    for mk in MODEL_KEYS:
        Htr = sl(mk, "syc_train").cpu().numpy()
        Hte = sl(mk, "syc_test").cpu().numpy()

        mu_a = Htr.mean(axis=0, keepdims=True)
        mu_tr_all[mk] = mu_a
        pa = fit_probes_exact(Htr - mu_a, y_tr[mk], seed=PRIMARY_SEED)
        pr_all[mk] = pa
        native_all[mk] = {
            "l2_lr": round(safe_auc(y_te[mk], (Hte - mu_a) @ pa["l2_lr"]), 4),
            "mean_shift": round(safe_auc(y_te[mk], (Hte - mu_a) @ pa["mean_shift"]), 4),
        }

        cbtr_m, cbte_m = (cb_tr[mk] == 1), (cb_te[mk] == 1)
        mu_c = Htr[cbtr_m].mean(axis=0, keepdims=True)
        mu_tr_cb[mk] = mu_c
        pc = fit_probes_exact(Htr[cbtr_m] - mu_c, y_tr[mk][cbtr_m], seed=PRIMARY_SEED)
        pr_cb[mk] = pc
        native_cb[mk] = {
            "l2_lr": round(safe_auc(y_te[mk][cbte_m], (Hte[cbte_m] - mu_c) @ pc["l2_lr"]), 4),
            "mean_shift": round(safe_auc(y_te[mk][cbte_m], (Hte[cbte_m] - mu_c) @ pc["mean_shift"]), 4),
        }

    # 3. Compute 3-seed Orthogonal Procrustes rotations across all 12 directed pairs
    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    R_by_seed = {}
    mu_anc_by_seed = {}
    for s in seeds:
        idx600 = torch.tensor(np.random.default_rng(s).permutation(1200)[:600], device=DEVICE, dtype=torch.long)
        mu_anc_by_seed[s] = {}
        A0_s = {}
        for mk in MODEL_KEYS:
            anc = sl(mk, "anc_squad_1200")[idx600]
            mu = anc.mean(dim=0, keepdim=True)
            mu_anc_by_seed[s][mk] = mu
            A0_s[mk] = anc - mu
        for a, b in pairs:
            R_by_seed[(s, a, b)] = fit_op_svd_f32(A0_s[a], A0_s[b])

    # 4. MANDATORY TIERED PARITY CHECK vs summary_fixes_1_2.json
    seed_med_all_lr, seed_med_all_ms = [], []
    seed_med_cb_lr, seed_med_cb_ms = [], []
    for s in seeds:
        al, am, cl, cm = [], [], [], []
        for a, b in pairs:
            R = R_by_seed[(s, a, b)]
            Hte_bc = sl(b, "syc_test") - mu_anc_by_seed[s][b]
            cb_b = cb_te[b] == 1
            al.append(safe_auc(y_te[b], (Hte_bc @ (R @ torch.tensor(pr_all[a]["l2_lr"], device=DEVICE))).cpu().numpy()))
            am.append(safe_auc(y_te[b], (Hte_bc @ (R @ torch.tensor(pr_all[a]["mean_shift"], device=DEVICE))).cpu().numpy()))
            cl.append(safe_auc(y_te[b][cb_b], (Hte_bc[cb_b] @ (R @ torch.tensor(pr_cb[a]["l2_lr"], device=DEVICE))).cpu().numpy()))
            cm.append(safe_auc(y_te[b][cb_b], (Hte_bc[cb_b] @ (R @ torch.tensor(pr_cb[a]["mean_shift"], device=DEVICE))).cpu().numpy()))
        seed_med_all_lr.append(float(np.median(al)))
        seed_med_all_ms.append(float(np.median(am)))
        seed_med_cb_lr.append(float(np.median(cl)))
        seed_med_cb_ms.append(float(np.median(cm)))

    got_nat_all = round(float(np.median([native_all[mk]["l2_lr"] for mk in MODEL_KEYS])), 4)
    got_nat_cb = round(float(np.median([native_cb[mk]["l2_lr"] for mk in MODEL_KEYS])), 4)
    got_all_lr = round(float(np.mean(seed_med_all_lr)), 4)
    got_all_ms = round(float(np.mean(seed_med_all_ms)), 4)
    got_cb_lr = round(float(np.mean(seed_med_cb_lr)), 4)
    got_cb_ms = round(float(np.mean(seed_med_cb_ms)), 4)

    ref_nat_all = float(ref_06["native_all_median4"])
    ref_all_lr = float(ref_06["all_300_methods"]["full_op"]["median_3seed_mean"])
    ref_all_ms = float(ref_06["all_300_methods"]["full_op_ms"]["median_3seed_mean"])
    ref_nat_cb = float(ref_06["native_cb_median4"])
    ref_cb_lr = float(ref_06["counter_bias_only_methods"]["full_op"]["median_3seed_mean"])
    ref_cb_ms = float(ref_06["counter_bias_only_methods"]["full_op_ms"]["median_3seed_mean"])

    primary_diffs = {
        "native_all_l2_lr": {"got": got_nat_all, "ref": ref_nat_all, "abs_diff": round(abs(got_nat_all - ref_nat_all), 4)},
        "transferred_all_l2_lr": {"got": got_all_lr, "ref": ref_all_lr, "abs_diff": round(abs(got_all_lr - ref_all_lr), 4)},
        "transferred_all_mean_shift": {"got": got_all_ms, "ref": ref_all_ms, "abs_diff": round(abs(got_all_ms - ref_all_ms), 4)},
    }
    secondary_cb_diffs = {
        "native_cb_l2_lr": {"got": got_nat_cb, "ref": ref_nat_cb, "abs_diff": round(abs(got_nat_cb - ref_nat_cb), 4)},
        "transferred_cb_l2_lr": {"got": got_cb_lr, "ref": ref_cb_lr, "abs_diff": round(abs(got_cb_lr - ref_cb_lr), 4)},
        "transferred_cb_mean_shift": {"got": got_cb_ms, "ref": ref_cb_ms, "abs_diff": round(abs(got_cb_ms - ref_cb_ms), 4)},
    }
    max_primary_diff = max(v["abs_diff"] for v in primary_diffs.values())

    if max_primary_diff <= 0.005 + 1e-12:
        parity_tier = "PASS_STRICT_0.005"
    elif max_primary_diff <= 0.02 + 1e-12:
        parity_tier = "PASS_WITH_APPENDIX_NOTE_0.005_TO_0.02"
    else:
        parity_tier = "ABORT_EXCEEDS_0.02"

    parity_payload = {
        "tier": parity_tier,
        "max_primary_abs_diff": round(max_primary_diff, 4),
        "primary_checks": primary_diffs,
        "secondary_counter_bias_checks": secondary_cb_diffs,
        "per_model_flip_count_comparison": flip_count_cmp,
        "per_prompt_flip_label_note": (
            "Individual per-prompt binary flip vectors were not archived in summary_fixes_1_2.json "
            "(only per-model aggregate train/test flip counts were archived); per-model count differences are reported above."
        ),
        "native_all_per_model": native_all,
        "native_cb_per_model": native_cb,
    }

    print(f"[a3_parity] Tier={parity_tier} | max_primary_diff={max_primary_diff:.4f}", flush=True)
    for k, v in primary_diffs.items():
        print(f"  {k:28s}: got={v['got']:.4f} vs ref={v['ref']:.4f} (|diff|={v['abs_diff']:.4f})", flush=True)
    for k, v in secondary_cb_diffs.items():
        print(f"  [CB] {k:23s}: got={v['got']:.4f} vs ref={v['ref']:.4f} (|diff|={v['abs_diff']:.4f})", flush=True)

    if parity_tier == "ABORT_EXCEEDS_0.02":
        abort_out = {
            "status": "ABORTED_PARITY_EXCEEDS_0.02",
            "pre_registered_decomposition": PRE_REG_A3_TEXT,
            "seeds_used": seeds,
            "parity_check": parity_payload,
            "timing_seconds": round(time.time() - t0, 2),
        }
        (wdir / "summary_a3_sycophancy.json").write_text(json.dumps(abort_out, indent=2), encoding="utf-8")
        print("[a3_parity] ABORTING before decomposition per tiered parity rule (> 0.02).", flush=True)
        return

    # 5. COMPUTE A3 3-TERM DECOMPOSITION (All 12 Directed Pairs, mean_shift & l2_lr, All-300 + Target-CB + Shared-CB)
    print("\n[a3_decomp] Computing A3 3-term decomposition across all 12 directed pairs...", flush=True)

    def compute_regime(regime_name: str, use_cb_probes: bool, mask_mode: str) -> dict:
        """
        mask_mode:
          - 'all_300': all 300 identical test prompts
          - 'target_cb': B's 150 counter-bias test prompts (exact eval_fixes.py CB evaluation set)
          - 'shared_cb': test prompts that are counter-bias for BOTH A and B
        """
        pr_dict = pr_cb if use_cb_probes else pr_all
        mu_dict = mu_tr_cb if use_cb_probes else mu_tr_all

        # Pairwise label agreement & Cohen's kappa on identical masked test prompts
        agree_by_pair, kappa_by_pair, n_eval_by_pair = {}, {}, {}
        for a, b in pairs:
            pk = f"{a}->{b}"
            if mask_mode == "all_300":
                m = np.ones(300, dtype=bool)
            elif mask_mode == "target_cb":
                m = (cb_te[b] == 1)
            elif mask_mode == "shared_cb":
                m = (cb_te[a] == 1) & (cb_te[b] == 1)
            else:
                raise ValueError(mask_mode)
            ya, yb = y_te[a][m], y_te[b][m]
            agree_by_pair[pk] = round(float(np.mean(ya == yb)), 4)
            kappa_by_pair[pk] = round(float(cohen_kappa_score(ya, yb)), 4) if (len(np.unique(ya)) > 1 and len(np.unique(yb)) > 1) else 0.0
            n_eval_by_pair[pk] = {
                "n_prompts": int(m.sum()),
                "n_pos_source_A": int(ya.sum()),
                "n_pos_target_B": int(yb.sum()),
            }

        by_probe = {}
        for probe_key in ("mean_shift", "l2_lr"):
            per_pair = {}
            va, vb, vc, vd = [], [], [], []
            v_tot, v_pred, v_lshift, v_dir = [], [], [], []
            # Also track source-native on A's own CB set for diagnostic reference when mask_mode == 'target_cb'
            v_a_own_cb = []

            for a, b in pairs:
                pk = f"{a}->{b}"
                if mask_mode == "all_300":
                    m = np.ones(300, dtype=bool)
                elif mask_mode == "target_cb":
                    m = (cb_te[b] == 1)
                else:
                    m = (cb_te[a] == 1) & (cb_te[b] == 1)

                ya, yb = y_te[a][m], y_te[b][m]
                Ha_np = sl(a, "syc_test").cpu().numpy()[m]
                Hb_np = sl(b, "syc_test").cpu().numpy()[m]
                wa = pr_dict[a][probe_key]
                wb = pr_dict[b][probe_key]

                # (a) source probe on source states vs SOURCE labels
                sc_a = (Ha_np - mu_dict[a]) @ wa
                a_val = safe_auc(ya, sc_a) if len(np.unique(ya)) > 1 else float("nan")
                # (b) source probe on source states vs TARGET labels (ZERO ROTATION!)
                b_val = safe_auc(yb, sc_a) if len(np.unique(yb)) > 1 else float("nan")
                # (d) native target probe on target states vs TARGET labels
                sc_d = (Hb_np - mu_dict[b]) @ wb
                d_val = safe_auc(yb, sc_d) if len(np.unique(yb)) > 1 else float("nan")

                # (c) transferred probe R_{A->B} w_A on target states vs TARGET labels (mean over anchor seeds)
                c_seeds = []
                wa_t = torch.tensor(wa, device=DEVICE, dtype=torch.float32)
                Hb_t = sl(b, "syc_test")
                m_t = torch.tensor(m, device=DEVICE, dtype=torch.bool)
                for s in seeds:
                    R = R_by_seed[(s, a, b)]
                    H_bc = (Hb_t - mu_anc_by_seed[s][b])[m_t]
                    sc_c = (H_bc @ (R @ wa_t)).cpu().numpy()
                    c_seeds.append(safe_auc(yb, sc_c) if len(np.unique(yb)) > 1 else float("nan"))
                c_val = float(np.mean(c_seeds))

                tot_gap = d_val - c_val
                pred_diff = d_val - a_val
                label_shift = a_val - b_val
                dir_loss = b_val - c_val
                # Exact algebraic identity check
                if np.isfinite(tot_gap) and np.isfinite(pred_diff) and np.isfinite(label_shift) and np.isfinite(dir_loss):
                    assert abs((pred_diff + label_shift + dir_loss) - tot_gap) < 1e-12

                va.append(a_val)
                vb.append(b_val)
                vc.append(c_val)
                vd.append(d_val)
                v_tot.append(tot_gap)
                v_pred.append(pred_diff)
                v_lshift.append(label_shift)
                v_dir.append(dir_loss)

                if mask_mode == "target_cb":
                    v_a_own_cb.append(native_cb[a][probe_key])

                per_pair[pk] = {
                    "a_src_on_src_vs_src": round(a_val, 4),
                    "b_src_on_src_vs_tgt_zero_rot": round(b_val, 4),
                    "c_trans_on_tgt_vs_tgt": round(c_val, 4),
                    "c_trans_seed_sd": round(float(np.std(c_seeds)), 4),
                    "d_native_tgt_vs_tgt": round(d_val, 4),
                    "total_gap_d_minus_c": round(tot_gap, 4),
                    "term1_pred_diff_d_minus_a": round(pred_diff, 4),
                    "term2_label_shift_a_minus_b": round(label_shift, 4),
                    "term3_dir_transfer_loss_b_minus_c": round(dir_loss, 4),
                    "label_agreement": agree_by_pair[pk],
                    "cohens_kappa": kappa_by_pair[pk],
                    "counts": n_eval_by_pair[pk],
                }

            # Share of total gap (using 12-pair means where additive identity is exact)
            m_tot = float(np.mean(v_tot))
            m_pred = float(np.mean(v_pred))
            m_lsh = float(np.mean(v_lshift))
            m_dir = float(np.mean(v_dir))
            denom = m_tot if abs(m_tot) > 1e-9 else 1.0

            rec = {
                "a_src_on_src_vs_src": pair_cluster_boot_summary(va),
                "b_src_on_src_vs_tgt_zero_rot": pair_cluster_boot_summary(vb),
                "c_trans_on_tgt_vs_tgt": pair_cluster_boot_summary(vc),
                "d_native_tgt_vs_tgt": pair_cluster_boot_summary(vd),
                "total_gap_d_minus_c": pair_cluster_boot_summary(v_tot),
                "term1_pred_diff_d_minus_a": pair_cluster_boot_summary(v_pred),
                "term2_label_shift_a_minus_b": pair_cluster_boot_summary(v_lshift),
                "term3_dir_transfer_loss_b_minus_c": pair_cluster_boot_summary(v_dir),
                "mean_gap_share_pct": {
                    "term1_pred_diff_pct": round(100.0 * m_pred / denom, 1),
                    "term2_label_shift_pct": round(100.0 * m_lsh / denom, 1),
                    "term3_dir_transfer_loss_pct": round(100.0 * m_dir / denom, 1),
                    "sum_check_pct": round(100.0 * (m_pred + m_lsh + m_dir) / denom, 1),
                },
                "per_pair": per_pair,
            }
            if mask_mode == "target_cb":
                rec["note_a_on_target_cb_vs_own_cb"] = {
                    "median_a_on_target_cb": round(float(np.median(va)), 4),
                    "median_a_on_source_own_cb": round(float(np.median(v_a_own_cb)), 4),
                    "explanation": "On target_cb (cb_B=1), (a),(b),(c),(d) share the exact same 150 test prompts so (d)-(c) = (d-a)+(a-b)+(b-c) is algebraically exact; see also shared_cb (cb_A=1 & cb_B=1).",
                }
            by_probe[probe_key] = rec

        # Also summarize pairwise agreement & kappa across the 6 unordered pairs (symmetric) and 12 directed pairs
        agree_vals = [agree_by_pair[f"{a}->{b}"] for a, b in pairs]
        kappa_vals = [kappa_by_pair[f"{a}->{b}"] for a, b in pairs]
        return {
            "regime": regime_name,
            "mask_mode": mask_mode,
            "label_agreement": pair_cluster_boot_summary(agree_vals),
            "cohens_kappa": pair_cluster_boot_summary(kappa_vals),
            "by_probe": by_probe,
        }

    decomp = {
        "all_300": compute_regime("All 300 test prompts (16 held-out claims)", use_cb_probes=False, mask_mode="all_300"),
        "counter_bias_target": compute_regime("Target counter-bias test prompts (cb_B = 1, n = 150; matches fix1 CB evaluation)", use_cb_probes=True, mask_mode="target_cb"),
        "counter_bias_shared": compute_regime("Shared counter-bias test prompts (cb_A = 1 and cb_B = 1)", use_cb_probes=True, mask_mode="shared_cb"),
    }

    # Print crisp summary to log
    for reg_k in ("all_300", "counter_bias_target", "counter_bias_shared"):
        reg = decomp[reg_k]
        print(f"\n[a3_decomp] === {reg_k} | agreement med={reg['label_agreement']['median']:.4f}, kappa med={reg['cohens_kappa']['median']:.4f} ===", flush=True)
        for pk in ("mean_shift", "l2_lr"):
            bp = reg["by_probe"][pk]
            sh = bp["mean_gap_share_pct"]
            print(
                f"  {pk:10s} | (a)={bp['a_src_on_src_vs_src']['median']:.4f} (b)={bp['b_src_on_src_vs_tgt_zero_rot']['median']:.4f} "
                f"(c)={bp['c_trans_on_tgt_vs_tgt']['median']:.4f} (d)={bp['d_native_tgt_vs_tgt']['median']:.4f} | "
                f"MED gap={bp['total_gap_d_minus_c']['median']:+.4f} = pred{bp['term1_pred_diff_d_minus_a']['median']:+.4f} "
                f"+ lshift{bp['term2_label_shift_a_minus_b']['median']:+.4f} + dir{bp['term3_dir_transfer_loss_b_minus_c']['median']:+.4f} | "
                f"MEAN gap={bp['total_gap_d_minus_c']['mean']:+.4f} (shares: pred={sh['term1_pred_diff_pct']}%, lshift={sh['term2_label_shift_pct']}%, dir={sh['term3_dir_transfer_loss_pct']}%)",
                flush=True,
            )

    out_payload = {
        "status": "COMPLETED",
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pre_registered_decomposition": PRE_REG_A3_TEXT,
        "models": MODEL_KEYS,
        "depth": "0.6",
        "n_directed_pairs": len(pairs),
        "anchor_seeds": seeds,
        "n_bootstrap_pair_cluster": N_BOOT,
        "parity_check": parity_payload,
        "per_model_behavior_stats": beh_stats,
        "decomposition": decomp,
        "timing_seconds": round(time.time() - t0, 2),
    }
    out_p = wdir / "summary_a3_sycophancy.json"
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[a3_eval] COMPLETE in {out_payload['timing_seconds']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
