#!/usr/bin/env python3
"""
Exploratory (NOT pre-registered) local CPU source-family scaling check:
Evaluates LOFO family-balanced mean_shift transfer across all C(3, k_fam)
out-of-family source-family subsets for k_fam in {1, 2, 3} at depth 0.6 -> 0.6
across all 6 target models, 4 mechanism tasks, and 3 anchor seeds.

Reuses the exact saved fp16 activations and splits from v5-four-family-multisource
($0.00 GPU spend) and verifies exact parity at k_fam = 3 against summary_four_family.json.
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)

SEEDS = [42, 1337, 2026]
ALL_MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b", "llama31_8b", "olmo3_7b"]
MODEL_FAMILY = {
    "qwen3_4b": "qwen",
    "qwen35_9b": "qwen",
    "gemma4_e4b": "gemma",
    "gemma4_12b": "gemma",
    "llama31_8b": "llama",
    "olmo3_7b": "olmo",
}
TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]


def fit_op_svd(A0: torch.Tensor, B0: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    A0 = A0.to(dtype=dtype)
    B0 = B0.to(dtype=dtype)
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


def normalize_vec(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp_min(1e-12)


def signed_cos(u: torch.Tensor, v: torch.Tensor) -> float:
    un, vn = float(u.norm().item()), float(v.norm().item())
    if un < 1e-15 or vn < 1e-15:
        return 0.0
    return float(max(-1.0, min(1.0, float(torch.dot(u, v).item()) / (un * vn))))


def mean_shift_vec(X: torch.Tensor, y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    X64 = X.to(dtype=torch.float64)
    y_t = torch.tensor(y, dtype=torch.long)
    delta = X64[y_t == 1].mean(dim=0) - X64[y_t == 0].mean(dim=0)
    w64 = normalize_vec(delta)
    return w64, w64.to(dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-dir", type=str, default="./activations")
    parser.add_argument("--ref-v5", type=str, default="results/summary_four_family.json")
    parser.add_argument("--out", type=str, default="results/summary_family_scaling.json")
    args = parser.parse_args()

    t0 = time.time()
    act_dir = Path(args.act_dir)
    with gzip.open(act_dir / "splits_svop.json.gz", "rt", encoding="utf-8") as gz:
        splits = json.load(gz)

    H32, H64 = {}, {}
    slices = None
    for mk in ALL_MODELS:
        z = np.load(act_dir / f"states_{mk}_fp16.npz")
        meta = json.loads(str(z["meta_json"]))
        if slices is None:
            slices = meta["slices"]
        arr32 = z["H"].astype(np.float32)
        # Depth index 1 = 0.6
        H32[mk] = torch.tensor(arr32[1], dtype=torch.float32)
        H64[mk] = torch.tensor(arr32[1], dtype=torch.float64)
        z.close()

    def sl32(mk: str, name: str) -> torch.Tensor:
        a, b = slices[name]
        return H32[mk][a:b, :]

    def sl64(mk: str, name: str) -> torch.Tensor:
        a, b = slices[name]
        return H64[mk][a:b, :]

    y_tr = {t: np.array(splits["tasks"][t]["train_labels"], dtype=np.int32) for t in TASKS}
    y_te = {t: np.array(splits["tasks"][t]["test_labels"], dtype=np.int32) for t in TASKS}

    # Native mean_shift probes & native AUROCs
    w_ms64, w_ms32, nat_auroc = {}, {}, {}
    for mk in ALL_MODELS:
        for t in TASKS:
            Htr32 = sl32(mk, f"{t}_train")
            mu_tr = Htr32.mean(dim=0, keepdim=True)
            w64, w32 = mean_shift_vec(sl64(mk, f"{t}_train"), y_tr[t])
            w_ms64[(mk, t)] = w64
            w_ms32[(mk, t)] = w32
            sc_nat = ((sl32(mk, f"{t}_test") - mu_tr) @ w32).numpy()
            nat_auroc[(mk, t)] = float(roc_auc_score(y_te[t], sc_nat))

    seed_anc_idx = {s: torch.tensor(np.random.default_rng(s).permutation(1200)[:600], dtype=torch.long) for s in SEEDS}

    # Store per-(task, target, k_fam, seed) mean over C(3, k_fam) subsets
    store_auc = {t: {b: {k: [] for k in (1, 2, 3)} for b in ALL_MODELS} for t in TASKS}
    store_auc_medsub = {t: {b: {k: [] for k in (1, 2, 3)} for b in ALL_MODELS} for t in TASKS}
    store_cos = {t: {b: {k: [] for k in (1, 2, 3)} for b in ALL_MODELS} for t in TASKS}
    store_single_model_med = {t: {b: [] for b in ALL_MODELS} for t in TASKS}

    for s in SEEDS:
        idx600 = seed_anc_idx[s]
        mu32, A0_32, A0_64 = {}, {}, {}
        for mk in ALL_MODELS:
            a32 = sl32(mk, "anc_squad_1200")[idx600]
            m32 = a32.mean(dim=0, keepdim=True)
            mu32[mk], A0_32[mk] = m32, a32 - m32
            a64 = sl64(mk, "anc_squad_1200")[idx600]
            A0_64[mk] = a64 - a64.mean(dim=0, keepdim=True)

        # Precompute rotations for out-of-family pairs
        R32, R64 = {}, {}
        for a in ALL_MODELS:
            for b in ALL_MODELS:
                if MODEL_FAMILY[a] != MODEL_FAMILY[b]:
                    R32[(a, b)] = fit_op_svd(A0_32[a], A0_32[b], torch.float32)
                    R64[(a, b)] = fit_op_svd(A0_64[a], A0_64[b], torch.float64)

        for b in ALL_MODELS:
            fam_b = MODEL_FAMILY[b]
            src_pool = [a for a in ALL_MODELS if MODEL_FAMILY[a] != fam_b]
            by_fam: dict[str, list[str]] = {}
            for a in src_pool:
                by_fam.setdefault(MODEL_FAMILY[a], []).append(a)
            other_fams = sorted(by_fam.keys())
            assert len(other_fams) == 3

            for t in TASKS:
                H_te_c = sl32(b, f"{t}_test") - mu32[b]
                w_nat_b = w_ms64[(b, t)]

                # Family-averaged vectors in target space (matches LOFO-MeanShift-FamBal)
                u32 = {a: normalize_vec(R32[(a, b)] @ w_ms32[(a, t)]) for a in src_pool}
                u64 = {a: normalize_vec(R64[(a, b)] @ w_ms64[(a, t)]) for a in src_pool}
                fam_v32 = {f: torch.stack([u32[a] for a in by_fam[f]], dim=0).mean(dim=0) for f in other_fams}
                fam_v64 = {f: torch.stack([u64[a] for a in by_fam[f]], dim=0).mean(dim=0) for f in other_fams}

                # Also record individual single-model OOF median for reference
                s_aucs = [float(roc_auc_score(y_te[t], (H_te_c @ u32[a]).numpy())) for a in src_pool]
                store_single_model_med[t][b].append(float(np.median(s_aucs)))

                for k_fam in (1, 2, 3):
                    sub_aucs, sub_coss = [], []
                    for comb in itertools.combinations(other_fams, k_fam):
                        w_sub32 = normalize_vec(torch.stack([fam_v32[f] for f in comb], dim=0).mean(dim=0))
                        w_sub64 = normalize_vec(torch.stack([fam_v64[f] for f in comb], dim=0).mean(dim=0))
                        sc = (H_te_c @ w_sub32).numpy()
                        sub_aucs.append(float(roc_auc_score(y_te[t], sc)))
                        sub_coss.append(signed_cos(w_sub64, w_nat_b))
                    store_auc[t][b][k_fam].append(float(np.mean(sub_aucs)))
                    store_auc_medsub[t][b][k_fam].append(float(np.median(sub_aucs)))
                    store_cos[t][b][k_fam].append(float(np.mean(sub_coss)))

    # Parity check against summary_four_family.json at k_fam = 3
    ref_v5 = json.loads(Path(args.ref_v5).read_text(encoding="utf-8"))
    ref_pb = ref_v5["by_depth"]["0.6"]["part_b_lofo"]["tasks"]

    tasks_out = {}
    max_parity_diff = 0.0
    for t in TASKS:
        per_target = {}
        k_aucs_t = {1: [], 2: [], 3: []}
        k_coss_t = {1: [], 2: [], 3: []}
        d12_list, d23_list = [], []
        g_closed = {1: [], 2: [], 3: []}

        for b in ALL_MODELS:
            smed_b = float(np.mean(store_single_model_med[t][b]))
            nat_b = nat_auroc[(b, t)]
            denom = nat_b - smed_b
            a1 = float(np.mean(store_auc[t][b][1]))
            a2 = float(np.mean(store_auc[t][b][2]))
            a3 = float(np.mean(store_auc[t][b][3]))
            c1 = float(np.mean(store_cos[t][b][1]))
            c2 = float(np.mean(store_cos[t][b][2]))
            c3 = float(np.mean(store_cos[t][b][3]))

            # Assert parity at k_fam = 3 against v5 LOFO-MeanShift-FamBal
            ref_a3 = ref_pb[t]["per_target"][b]["fambal_auroc"]
            diff = abs(a3 - ref_a3)
            max_parity_diff = max(max_parity_diff, diff)
            assert diff <= 2e-4, f"Parity failure on {t}/{b}: got {a3:.4f} vs v5 {ref_a3:.4f}"

            k_aucs_t[1].append(a1); k_aucs_t[2].append(a2); k_aucs_t[3].append(a3)
            k_coss_t[1].append(c1); k_coss_t[2].append(c2); k_coss_t[3].append(c3)
            d12_list.append(a2 - a1)
            d23_list.append(a3 - a2)
            if denom > 1e-6:
                g_closed[1].append((a1 - smed_b) / denom)
                g_closed[2].append((a2 - smed_b) / denom)
                g_closed[3].append((a3 - smed_b) / denom)

            per_target[b] = {
                "single_model_oof_med": round(smed_b, 4),
                "native_mean_shift": round(nat_b, 4),
                "k1_auroc": round(a1, 4),
                "k2_auroc": round(a2, 4),
                "k3_auroc": round(a3, 4),
                "delta_1_to_2": round(a2 - a1, 4),
                "delta_2_to_3": round(a3 - a2, 4),
                "k1_cos": round(c1, 4),
                "k2_cos": round(c2, 4),
                "k3_cos": round(c3, 4),
            }

        tasks_out[t] = {
            "by_k_fam": {
                str(k): {
                    "auroc_med6": round(float(np.median(k_aucs_t[k])), 4),
                    "auroc_mean6": round(float(np.mean(k_aucs_t[k])), 4),
                    "cos_med6": round(float(np.median(k_coss_t[k])), 4),
                    "gap_closed_vs_single_model_med6": round(float(np.median(g_closed[k])), 4) if g_closed[k] else None,
                }
                for k in (1, 2, 3)
            },
            "median_delta_1_to_2": round(float(np.median(d12_list)), 4),
            "median_delta_2_to_3": round(float(np.median(d23_list)), 4),
            "n_targets_2_beats_1": int(sum(1 for x in d12_list if x > 0.0)),
            "n_targets_3_beats_2": int(sum(1 for x in d23_list if x > 0.0)),
            "per_target": per_target,
        }

    out = {
        "experiment": "exploratory_source_family_scaling_k1_2_3",
        "exploratory": True,
        "pre_registered": False,
        "depth": "0.6->0.6",
        "seeds": SEEDS,
        "models": ALL_MODELS,
        "parity_check_vs_v5_k3_max_abs_diff": round(max_parity_diff, 6),
        "tasks": tasks_out,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {out['runtime_seconds']}s | max parity diff vs v5 k=3: {max_parity_diff:.6f}")
    for t in TASKS:
        tk = tasks_out[t]
        b = tk["by_k_fam"]
        print(
            f"  {t:11s}: k1={b['1']['auroc_med6']:.4f} -> k2={b['2']['auroc_med6']:.4f} -> k3={b['3']['auroc_med6']:.4f} "
            f"| med d(1->2)={tk['median_delta_1_to_2']:+.4f} ({tk['n_targets_2_beats_1']}/6) "
            f"| med d(2->3)={tk['median_delta_2_to_3']:+.4f} ({tk['n_targets_3_beats_2']}/6) "
            f"| cos: {b['1']['cos_med6']:.4f}->{b['2']['cos_med6']:.4f}->{b['3']['cos_med6']:.4f}"
        )


if __name__ == "__main__":
    main()
