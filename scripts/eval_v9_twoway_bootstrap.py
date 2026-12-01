#!/usr/bin/env python3
r"""
v9 Exp V9-C ($0 Local CPU, OMP_NUM_THREADS=4):
  2,000-resample Two-Way (Source-Model x Target-Model) Pigeonhole Cluster Bootstrap
  alongside standard 15-unordered-pair cluster bootstrap CIs and LOMO/LOFO-Fam
  sensitivity bounds for ALL headline comparisons!
  Outputs: results/v9_twoway_bootstrap.json.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PK_RES = REPO_ROOT / "results"
REPO_RES = REPO_ROOT / "results"

MODELS = ["qwen3_4b", "gemma4_e4b", "llama31_8b", "olmo3_7b", "qwen35_9b", "gemma4_12b"]
FAMILIES = {
    "qwen3_4b": "qwen", "qwen35_9b": "qwen",
    "gemma4_e4b": "gemma", "gemma4_12b": "gemma",
    "llama31_8b": "llama", "olmo3_7b": "olmo",
}
M_IDX = {m: i for i, m in enumerate(MODELS)}
PAIRS = [(a, b) for a in MODELS for b in MODELS if a != b]
UNORDERED_PAIRS = [(MODELS[i], MODELS[j]) for i in range(len(MODELS)) for j in range(i + 1, len(MODELS))]
CORE_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
INDOM_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff", "deepset"]


def to_mat(pair_dict: dict[str, float]) -> np.ndarray:
    """Convert {'a->b': val} (30 directed pairs) into 6x6 matrix with NaN on diagonal."""
    mat = np.full((6, 6), np.nan, dtype=np.float64)
    for k, v in pair_dict.items():
        a, b = k.split("->")
        if a in M_IDX and b in M_IDX and a != b:
            mat[M_IDX[a], M_IDX[b]] = float(v)
    return mat


def bootstrap_pair_and_twoway(pair_dict: dict[str, float], agg: str = "median", n_boot: int = 2000, seed: int = 42) -> dict:
    """
    Compute point estimate, 15-unordered-pair cluster bootstrap 95% CI, AND
    2,000-resample Two-Way (Source x Target) Pigeonhole Cluster Bootstrap 95% CI:
      In each draw b: sample S^(b) (6 sources w/ replacement) and T^(b) (6 targets w/ replacement)
      independently, collect all valid off-diagonal pairs {(s, t) in S^(b) x T^(b) : s != t},
      and compute median/mean!
    """
    mat = to_mat(pair_dict)
    valid_vals = mat[~np.isnan(mat)]
    pt_med = float(np.median(valid_vals))
    pt_mean = float(np.mean(valid_vals))

    # 1. Standard pair-cluster bootstrap (15 unordered pairs)
    clusters = np.array([[mat[M_IDX[a], M_IDX[b]], mat[M_IDX[b], M_IDX[a]]] for (a, b) in UNORDERED_PAIRS], dtype=np.float64)
    rng1 = np.random.default_rng(seed)
    idx1 = rng1.integers(0, len(clusters), size=(n_boot, len(clusters)))
    samp1 = clusters[idx1].reshape(n_boot, -1)
    b1 = np.median(samp1, axis=1) if agg == "median" else np.mean(samp1, axis=1)
    lo1, hi1 = np.percentile(b1, [2.5, 97.5])

    # 2. Two-way (Source x Target) pigeonhole cluster bootstrap
    rng2 = np.random.default_rng(seed + 1000)
    b2 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng2.integers(0, 6, size=6)
        t_idx = rng2.integers(0, 6, size=6)
        sub = mat[np.ix_(s_idx, t_idx)]
        vals = sub[~np.isnan(sub)]
        if len(vals) == 0:
            vals = valid_vals
        b2[b] = float(np.median(vals)) if agg == "median" else float(np.mean(vals))
    lo2, hi2 = np.percentile(b2, [2.5, 97.5])

    # 3. LOMO (6 runs) and LOFO-Fam (4 runs) min-max sensitivity bounds
    lomo_vals = []
    for m in MODELS:
        sub_v = [float(v) for k, v in pair_dict.items() if m not in k.split("->")]
        lomo_vals.append(float(np.median(sub_v)) if agg == "median" else float(np.mean(sub_v)))
    lofo_vals = []
    for fam in sorted(set(FAMILIES.values())):
        sub_v = [float(v) for k, v in pair_dict.items() if FAMILIES[k.split("->")[0]] != fam and FAMILIES[k.split("->")[1]] != fam]
        lofo_vals.append(float(np.median(sub_v)) if agg == "median" else float(np.mean(sub_v)))

    return {
        "agg": agg,
        "point": round(pt_med if agg == "median" else pt_mean, 6),
        "median": round(pt_med, 6),
        "mean": round(pt_mean, 6),
        "lomo_minmax": [round(min(lomo_vals), 6), round(max(lomo_vals), 6)],
        "lofo_fam_minmax": [round(min(lofo_vals), 6), round(max(lofo_vals), 6)],
        "pair_cluster_ci95": [round(float(lo1), 6), round(float(hi1), 6)],
        "twoway_cluster_ci95": [round(float(lo2), 6), round(float(hi2), 6)],
        "pair_ci_excludes_zero": bool(lo1 > 0.0 or hi1 < 0.0),
        "twoway_ci_excludes_zero": bool(lo2 > 0.0 or hi2 < 0.0),
    }


def diff_dicts(da: dict[str, float], db: dict[str, float]) -> dict[str, float]:
    return {k: float(da[k]) - float(db[k]) for k in da if k in db}


def main() -> None:
    canon = json.loads((PK_RES / "v9_canonical_tables.json").read_text(encoding="utf-8"))
    indom = json.loads((PK_RES / "v9_indomain_anchors.json").read_text(encoding="utf-8"))

    out = {
        "experiment": "v9_twoway_source_x_target_cluster_bootstrap",
        "n_boot": 2000,
        "method": "Independent resampling of M=6 source models and M=6 target models with replacement, retaining all off-diagonal valid directed pairs (s != t) per draw.",
        "comparisons": {},
    }

    # 1. Bakker & Louizos deltas (from canonical Table 15)
    t15d = canon["table15_bakker"]["paired_deltas"]
    out["comparisons"]["bakker_deltas"] = {}
    for k, obj in t15d.items():
        out["comparisons"]["bakker_deltas"][k] = {
            "core4_mean": bootstrap_pair_and_twoway(obj["core4_mean"]["per_pair"], agg="median"),
            "all6_mean": bootstrap_pair_and_twoway(obj["all6_mean"]["per_pair"], agg="median"),
            "xstest_5pct_rec": bootstrap_pair_and_twoway(obj["xstest_5pct_rec"]["per_pair"], agg="median"),
        }

    # 2. Mixed-Domain & Unlabeled In-Domain Anchor deltas
    out["comparisons"]["mixed_anchors"] = {
        "mixed_600_minus_squad_600_core4_ms": bootstrap_pair_and_twoway(indom["paired_deltas"]["mixed_600_minus_squad_600"]["ms"]["core4_mean"]["per_pair"], agg="median"),
        "mixed_600_minus_squad_600_deepset_ms": bootstrap_pair_and_twoway(indom["paired_deltas"]["mixed_600_minus_squad_600"]["ms"]["per_task"]["deepset"]["per_pair"], agg="median"),
        "mixed_600_minus_squad_600_deepset_l2lr_trc": bootstrap_pair_and_twoway(indom["paired_deltas"]["mixed_600_minus_squad_600"]["l2lr_trc"]["per_task"]["deepset"]["per_pair"], agg="median"),
        "mixed_5000_minus_squad_5000_core4_ms": bootstrap_pair_and_twoway(indom["paired_deltas"]["mixed_5000_minus_squad_5000"]["ms"]["core4_mean"]["per_pair"], agg="median"),
        "mixed_5000_minus_squad_5000_deepset_l2lr_trc": bootstrap_pair_and_twoway(indom["paired_deltas"]["mixed_5000_minus_squad_5000"]["l2lr_trc"]["per_task"]["deepset"]["per_pair"], agg="median"),
    }
    out["comparisons"]["indomain_anchors"] = {"vs_squad_600": {}, "vs_mixed_600": {}}
    for ref_key, src_key in [("vs_squad_600", "indomain_deltas_vs_squad600"), ("vs_mixed_600", "indomain_deltas_vs_mixed600")]:
        for pt in ("ms", "l2lr_trc"):
            out["comparisons"]["indomain_anchors"][ref_key][pt] = {
                "core4_mean": bootstrap_pair_and_twoway(indom[src_key][pt]["core4_mean"]["per_pair"], agg="median"),
                **{t: bootstrap_pair_and_twoway(indom[src_key][pt]["per_task"][t]["per_pair"], agg="median") for t in INDOM_TASKS},
            }

    # 3. Mean-Shift vs. l2_lr(C*) (canonical N=600 SQuAD)
    sq_ms = indom["conditions"]["squad_600"]["ms"]
    sq_lr = indom["conditions"]["squad_600"]["l2lr_anc"]
    out["comparisons"]["meanshift_minus_l2lr_cstar"] = {
        "core4_mean": bootstrap_pair_and_twoway(diff_dicts(sq_ms["core4_mean"]["per_pair"], sq_lr["core4_mean"]["per_pair"]), agg="median"),
        **{t: bootstrap_pair_and_twoway(diff_dicts(sq_ms["per_task"][t]["auroc"]["per_pair"], sq_lr["per_task"][t]["auroc"]["per_pair"]), agg="median") for t in CORE_TASKS},
    }

    # 4. Map-Side Procrustes vs M1-M5 (N=600 canonical from Table 12; note sign M0 - alt = -(alt - M0))
    t12d = canon["table12_mapfamily_n600"]["deltas_ms_vs_m0"]
    out["comparisons"]["map_side_n600_m0_minus_alt"] = {}
    for mn, d_obj in t12d.items():
        neg_4t = {k: -float(v) for k, v in d_obj["four_task_mean"]["per_pair"].items()}
        out["comparisons"]["map_side_n600_m0_minus_alt"][mn] = {
            "core4_mean": bootstrap_pair_and_twoway(neg_4t, agg="median"),
            **{t: bootstrap_pair_and_twoway({k: -float(v) for k, v in d_obj[t]["per_pair"].items()}, agg="median") for t in CORE_TASKS},
        }

    # 5. Map-Side N=20,000 Procrustes vs Ridge/KRR/ResMLP/MLP (from v8_map_mechanism.json if per-pair stored, else summary_nonlinear_map.json)
    nl_p = REPO_RES / "summary_nonlinear_map.json"
    if nl_p.exists():
        nl = json.loads(nl_p.read_text(encoding="utf-8"))
        maps20 = nl.get("by_N", {}).get("20000", {}).get("maps", {})
        if "procrustes" in maps20 and "per_pair" in maps20["procrustes"].get("mean_shift", {}).get("hh_rlhf", {}):
            out["comparisons"]["map_side_n20k_m0_minus_alt"] = {}
            for alt in ("ridge", "procrustes_res_mlp", "mlp_scratch", "krr_rbf"):
                d_4t = {}
                for (a, b) in PAIRS:
                    pk = f"{a}->{b}"
                    d_4t[pk] = float(np.mean([
                        float(maps20["procrustes"]["mean_shift"][t]["per_pair"][pk]) - float(maps20[alt]["mean_shift"][t]["per_pair"][pk])
                        for t in CORE_TASKS
                    ]))
                out["comparisons"]["map_side_n20k_m0_minus_alt"][alt] = bootstrap_pair_and_twoway(d_4t, agg="median")

    # 6. Leave-One-Family-Out Multi-Source Averaging vs Single-Source OOF pairs (two-way over OOF pairs!)
    fs = canon["table22_fig2a_fewshot"]
    out["comparisons"]["lofo_multisource_minus_single_oof"] = {}
    for t in CORE_TASKS:
        lofo_t = fs[t]["lofo_per_target"]
        sq_p = sq_ms["per_task"][t]["auroc"]["per_pair"]
        # Build OOF pair gain matrix: lofo(tgt) - single(src->tgt) for src,tgt in different families (NaN within family & diagonal)
        mat = np.full((6, 6), np.nan, dtype=np.float64)
        oof_vals = []
        for (a, b) in PAIRS:
            if FAMILIES[a] != FAMILIES[b]:
                v = float(lofo_t[b]) - float(sq_p[f"{a}->{b}"])
                mat[M_IDX[a], M_IDX[b]] = v
                oof_vals.append(v)
        # Two-way bootstrap on OOF matrix + 6-target cluster bootstrap
        rng2 = np.random.default_rng(142)
        b2 = np.empty(2000, dtype=np.float64)
        for bi in range(2000):
            s_i = rng2.integers(0, 6, size=6)
            t_i = rng2.integers(0, 6, size=6)
            sub = mat[np.ix_(s_i, t_i)]
            vals = sub[~np.isnan(sub)]
            b2[bi] = float(np.median(vals)) if len(vals) > 0 else float(np.median(oof_vals))
        lo2, hi2 = np.percentile(b2, [2.5, 97.5])
        # 6-target median gain (lofo(t) - single_med(t))
        t_diffs = np.array([float(lofo_t[m]) - float(fs[t]["single_per_target"][m]) for m in MODELS], dtype=np.float64)
        rng_t = np.random.default_rng(242)
        bt = np.median(t_diffs[rng_t.integers(0, 6, size=(2000, 6))], axis=1)
        lot, hit = np.percentile(bt, [2.5, 97.5])
        out["comparisons"]["lofo_multisource_minus_single_oof"][t] = {
            "target6_median_delta": round(float(np.median(t_diffs)), 6),
            "target6_ci95": [round(float(lot), 6), round(float(hit), 6)],
            "oof_pair_median_delta": round(float(np.median(oof_vals)), 6),
            "twoway_oof_ci95": [round(float(lo2), 6), round(float(hi2), 6)],
            "twoway_ci_excludes_zero": bool(lo2 > 0.0),
        }

    # Evaluate pre-registered V9-A In-Domain verdict cleanly using BOTH pair-cluster AND two-way CIs!
    def _eval_verdict(ref_key: str, pt: str = "ms") -> dict:
        d = out["comparisons"]["indomain_anchors"][ref_key][pt]
        n_beat = 0
        any_lose = False
        per_t = {}
        for t in INDOM_TASKS:
            o = d[t]
            beat = (o["median"] >= 0.01) and (o["pair_cluster_ci95"][0] > 0.0) and (o["twoway_cluster_ci95"][0] > 0.0)
            lose = o["median"] < -0.005
            if beat:
                n_beat += 1
            if lose:
                any_lose = True
            per_t[t] = {"delta_med": o["median"], "pair_ci": o["pair_cluster_ci95"], "twoway_ci": o["twoway_cluster_ci95"], "beat_001": beat, "lose_005": lose}
        verdict = "IN-DOMAIN BEATS BASELINE" if (n_beat >= 3 and not any_lose) else "DOMAIN-SPECIFIC GAIN ONLY / MIXED-EQUIVALENT"
        return {"n_domains_beating_bar": n_beat, "any_domain_loss_gt_005": any_lose, "verdict": verdict, "per_domain": per_t}

    out["indomain_prereg_verdict"] = {
        "vs_squad_600_ms": _eval_verdict("vs_squad_600", "ms"),
        "vs_mixed_600_ms": _eval_verdict("vs_mixed_600", "ms"),
        "vs_squad_600_l2lr_trc": _eval_verdict("vs_squad_600", "l2lr_trc"),
        "vs_mixed_600_l2lr_trc": _eval_verdict("vs_mixed_600", "l2lr_trc"),
    }

    txt = json.dumps(out, indent=2)
    (REPO_RES / "v9_twoway_bootstrap.json").write_text(txt, encoding="utf-8")
    print("[v9_twoway] Saved results/v9_twoway_bootstrap.json!")
    print("[v9_twoway] Verdict vs SQuAD (ms):", out["indomain_prereg_verdict"]["vs_squad_600_ms"]["verdict"], f"({out['indomain_prereg_verdict']['vs_squad_600_ms']['n_domains_beating_bar']}/5)")
    print("[v9_twoway] Verdict vs Mixed (ms):", out["indomain_prereg_verdict"]["vs_mixed_600_ms"]["verdict"], f"({out['indomain_prereg_verdict']['vs_mixed_600_ms']['n_domains_beating_bar']}/5)")


if __name__ == "__main__":
    main()
